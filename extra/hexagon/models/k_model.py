# Openpilot k-model (FastViT + streaming KV + map_encoder + navigation + Plan Diffusion Head) on Hexagon v68 DSP.
# Loads format "2" kmodel.safetensors:
#   - FastViT 16-bit HMX/HVX vision backbone (fastvit_ops.py)
#   - Float32 activations + 16-bit HMX weights for policy, streaming KV transformers, map encoder, and PDH (kmodel_ops.py + ops.py)
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.uop.ops import UOp
from extra.hexagon.layout import (
  read_safetensors, fields, WeightArena, pack_pointwise, pack_depthwise, pack_gelu_channels,
  pack_linear_f32, pack_matrix_f32, chunk_size, assemble,
)
from extra.hexagon.ops import HMXLinear, hvx_rectify
from extra.hexagon.fastvit_ops import FASTVIT_STATE_BYTES, fastvit_reset, fastvit_forward
from extra.hexagon.kmodel_ops import (
  KMODEL_STATE_FLOATS,
  km_layernorm, km_rmsnorm,
  km_state_reset, km_state_step, km_ts_attn, km_pdh_ctx_update, km_pdh_attn, km_state_advance,
  km_map_encoder,
)

KMODEL_FORMAT = "2"


def _compute_zero_map_feat(ts: dict[str, np.ndarray]) -> np.ndarray:
  """Exact map_encoder(zeros(1,1,256,256)) precomputed in NumPy for instant zero-map fast path."""
  def conv3x3s2(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    c_in, h, wd = x.shape
    c_out = w.shape[0]
    oh, ow = h // 2, wd // 2
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.empty((c_in * 9, oh * ow), np.float32)
    idx = 0
    for c in range(c_in):
      for ky in range(3):
        for kx in range(3):
          cols[idx] = xp[c, ky:ky + h:2, kx:kx + wd:2].reshape(-1)
          idx += 1
    return (w.reshape(c_out, -1) @ cols).reshape(c_out, oh, ow)

  def gn_silu(x: np.ndarray, gw: np.ndarray, gb: np.ndarray, g: int) -> np.ndarray:
    c, h, wd = x.shape
    xg = x.reshape(g, -1)
    mu = xg.mean(axis=1, keepdims=True)
    var = ((xg - mu) ** 2).mean(axis=1, keepdims=True)
    y = ((xg - mu) / np.sqrt(var + 1e-5)).reshape(c, h, wd) * gw[:, None, None] + gb[:, None, None]
    return (y / (1.0 + np.exp(-np.clip(y, -40.0, 40.0)))).astype(np.float32)

  x = np.zeros((1, 256, 256), np.float32)
  for idx, g in enumerate((4, 8, 8, 8)):
    x = conv3x3s2(x, ts[f"map.conv{idx}.weight"].astype(np.float32))
    x = gn_silu(x, ts[f"map.gn{idx}.weight"].astype(np.float32), ts[f"map.gn{idx}.bias"].astype(np.float32), g)
  return x.reshape(64, 4, 4, 4, 4).mean(axis=(2, 4)).reshape(1024).astype(np.float32)


class KModel:
  """Openpilot k-model on Hexagon v68 DSP via tinygrad."""
  def __init__(self, weights_path: str, device: str = "DSP"):
    ts, meta = read_safetensors(weights_path)
    if meta.get("format") != KMODEL_FORMAT or meta.get("kind") != "kmodel":
      raise ValueError(f"{weights_path}: format {meta.get('format')} kind {meta.get('kind')}, expected format {KMODEL_FORMAT} kind kmodel")
    self.meta, self.device = meta, device
    self.output_slices = {k: slice(*v) for k, v in meta["output_slices"].items()}

    # Pack ALL constant weights (FastViT + policy + HMX chunks) into ONE 128-byte aligned DSP arena (1 DMA-buf FD total).
    ar = WeightArena()
    views: list[tuple[int, int, tuple[int, ...], object]] = []

    def stage(arr: np.ndarray, dt) -> int:
      a = np.ascontiguousarray(arr)
      off = ar.add(a)
      idx = len(views)
      views.append((off, a.nbytes, a.shape, dt))
      return idx

    def stage_f32(arr: np.ndarray) -> int:
      return stage(np.asarray(arr, np.float32), dtypes.float)

    def stage_i32(arr: np.ndarray) -> int:
      return stage(np.asarray(arr, np.int32), dtypes.int32)

    def stage_lin_quant(q: np.ndarray, step: np.ndarray, bias: np.ndarray | None = None, slot: int = 512 << 10) -> tuple:
      out_f, in_f = q.shape
      pad_in, pad_out = (-in_f) % 64, (-out_f) % 32
      qp = np.pad(q, ((0, pad_out), (0, pad_in))) if (pad_in or pad_out) else q
      sp = np.pad(np.asarray(step, np.float32), (0, pad_out), constant_values=np.float32(1e-12 / 32639)) if pad_out else np.asarray(step, np.float32)
      bp = np.zeros(out_f + pad_out, np.float32) if bias is None else np.pad(np.asarray(bias, np.float32), (0, pad_out))
      chunks, _ = pack_matrix_f32({"weight": qp, "step": sp, "bias": bp}, slot=slot, planes_param=False)
      bits = 16 if q.dtype == np.int16 else 8
      w_idx = stage(assemble([p for c in chunks for p in c]), dtypes.uint8)
      s_idx = stage(np.array([chunk_size(c) for c in chunks], dtype=np.uint32), dtypes.uint32)
      return (out_f, in_f, in_f + pad_in, out_f + pad_out, bits, w_idx, s_idx)

    def stage_lin(prefix: str) -> tuple:
      if prefix + ".step" in ts:
        return stage_lin_quant(ts[prefix + ".weight"], ts[prefix + ".step"], ts.get(prefix + ".bias"))
      w = ts[prefix + ".weight"]
      blob, sizes, pad_in, pad_out = pack_linear_f32(w, ts.get(prefix + ".bias"), bits=16)
      return (w.shape[0], w.shape[1], pad_in, pad_out, 16, stage(blob, dtypes.uint8), stage(sizes, dtypes.uint32))

    # 1. Pack FastViT 16-bit vision arena + offset table in exact fastvit_forward_run order
    fv_ar = WeightArena()
    offs: list[int] = [fv_ar.add(ts["gelu_table"])]
    offs.append(fv_ar.add(pack_pointwise(fields(ts, "stem0"))))
    offs.append(fv_ar.add(pack_gelu_channels(fields(ts, "stem0_gelu"))))
    offs.append(fv_ar.add(pack_depthwise(fields(ts, "stem1"))))
    offs.append(fv_ar.add(pack_gelu_channels(fields(ts, "stem1_gelu"))))
    offs.append(fv_ar.add(pack_pointwise(fields(ts, "stem2"))))
    offs.append(fv_ar.add(pack_gelu_channels(fields(ts, "stem2_gelu"))))
    for s, count in enumerate((2, 2, 6, 2)):
      if s > 0:
        offs.append(fv_ar.add(pack_depthwise(fields(ts, f"s{s}.down"))))
        offs.append(fv_ar.add(pack_pointwise(fields(ts, f"s{s}.mix"))))
        offs.append(fv_ar.add(pack_gelu_channels(fields(ts, f"s{s}.mix_gelu"))))
      for b in range(count):
        t = f"s{s}.b{b}."
        offs.append(fv_ar.add(pack_depthwise(fields(ts, t + "skip"))))
        offs.append(fv_ar.add(pack_depthwise(fields(ts, t + "wide"))))
        offs.append(fv_ar.add(pack_pointwise(fields(ts, t + "fc1"))))
        offs.append(fv_ar.add(pack_gelu_channels(fields(ts, t + "fc1_gelu"))))
        offs.append(fv_ar.add(pack_pointwise(fields(ts, t + "out"))))
    offs.append(fv_ar.add(pack_depthwise(fields(ts, "final"))))
    offs.append(fv_ar.add(np.ascontiguousarray(ts["final.step"], np.float32)))
    fv_arena_i = stage(fv_ar.to_numpy(), dtypes.uint8)
    fv_offs_i = stage(np.array(offs, dtype=np.uint32), dtypes.uint32)

    # 2. Curves
    curves = np.ascontiguousarray(ts["curves"], np.float32)
    gelu_erf_i = stage_f32(curves[0:128])
    gelu_tanh_i = stage_f32(curves[128:256])
    silu_i = stage_f32(curves[256:384])

    # 3. Vision head (SE + head.fc)
    vh_se1_s, vh_se2_s, vh_head_s = stage_lin("vh.se.fc1"), stage_lin("vh.se.fc2"), stage_lin("vh.head.fc")

    # 4. Point policy
    pp_mlp1_s = (stage_f32(ts["pp.summarizer.mlp1.norm.weight"]), stage_f32(ts["pp.summarizer.mlp1.norm.bias"]),
                 stage_lin("pp.summarizer.mlp1.c_fc"), stage_lin("pp.summarizer.mlp1.c_proj"))
    pp_mlp2_s = (stage_f32(ts["pp.summarizer.mlp2.norm.weight"]), stage_f32(ts["pp.summarizer.mlp2.norm.bias"]),
                 stage_lin("pp.summarizer.mlp2.c_fc"), stage_lin("pp.summarizer.mlp2.c_proj"))
    pp_names = ("lane_lines", "lane_lines_prob", "road_edges", "meta", "desire_pred",
                "wide_from_device_euler", "road_transform")
    pp_q = np.concatenate([ts[f"pp.final.{h}.weight"] for h in pp_names], axis=0)
    pp_s = np.concatenate([ts[f"pp.final.{h}.step"] for h in pp_names], axis=0)
    pp_b = np.concatenate([ts[f"pp.final.{h}.bias"] for h in pp_names], axis=0)
    pp_fused_s = stage_lin_quant(pp_q, pp_s, pp_b)
    pp_pose_mlp_s = (stage_f32(ts["pp.hydra.head_mlp.pose.norm.weight"]), stage_f32(ts["pp.hydra.head_mlp.pose.norm.bias"]),
                     stage_lin("pp.hydra.head_mlp.pose.c_fc"), stage_lin("pp.hydra.head_mlp.pose.c_proj"))
    pp_pose_final_s = stage_lin("pp.final.pose")
    pp_pose_scale_i = stage_f32(ts["pp.scale.pose"])

    # 5. Off-policy spatial MLP1/MLP2
    ts_mlp1_s = (stage_f32(ts["ts.mlp1.norm.weight"]), stage_f32(ts["ts.mlp1.norm.bias"]),
                 stage_lin("ts.mlp1.c_fc"), stage_lin("ts.mlp1.c_proj"))
    ts_mlp2_s = (stage_f32(ts["ts.mlp2.norm.weight"]), stage_f32(ts["ts.mlp2.norm.bias"]),
                 stage_lin("ts.mlp2.c_fc"), stage_lin("ts.mlp2.c_proj"))

    # 6. Map encoder & Navigation encoder
    map_w0_i = stage_f32(ts["map.conv0.weight"].reshape(-1))
    map_w1_i = stage_f32(ts["map.conv1.weight"].reshape(-1))
    map_w2_i = stage_f32(ts["map.conv2.weight"].reshape(-1))
    w3 = ts["map.conv3.weight"].astype(np.float32)
    blob3, sizes3, _, _ = pack_linear_f32(w3.reshape(w3.shape[0], -1), bias=None, bits=16, slot=512 << 10)
    assert len(sizes3) == 1
    map_w3_i = stage(blob3, dtypes.uint8)
    gn_parts = []
    for idx in range(4):
      gn_parts.extend([ts[f"map.gn{idx}.weight"].astype(np.float32), ts[f"map.gn{idx}.bias"].astype(np.float32)])
    map_gn_i = stage_f32(np.concatenate(gn_parts))
    map_zero_i = stage_f32(_compute_zero_map_feat(ts))
    map_proj_s, nav_fc0_s, nav_fc1_s = stage_lin("map.proj"), stage_lin("nav.fc0"), stage_lin("nav.fc1")

    # 7. Embeddings & Adapters
    ts_tpos_hist_i = stage_f32(ts["ts.temporal_pos_hist"])
    ts_tpos_live_i = stage_f32(ts["ts.temporal_pos_live"])
    ts_spos_i = stage_f32(ts["ts.spatial_pos"])
    ts_desire0_s, ts_desire2_s = stage_lin("ts.desire.0"), stage_lin("ts.desire.2")
    ts_traffic0_s, ts_traffic2_s = stage_lin("ts.traffic.0"), stage_lin("ts.traffic.2")
    ts_action_t0_s, ts_action_t2_s = stage_lin("ts.action_t.0"), stage_lin("ts.action_t.2")
    ts_nav_norm_i = (stage_f32(ts["ts.nav_adapter.norm.weight"]), stage_f32(ts["ts.nav_adapter.norm.bias"]))
    ts_nav1_s, ts_nav3_s = stage_lin("ts.nav_adapter.1"), stage_lin("ts.nav_adapter.3")
    ts_act_bias_i = stage_f32(ts["ts.act_bias"])
    ts_desire_idx_i = stage_i32(ts["ts.desire_idx"])

    # 8. 4-layer Temporal Transformer
    ts_layers_s = []
    for i in range(4):
      p = f"ts.l{i}."
      ts_layers_s.append({
        "an_w": stage_f32(ts[p + "attn.norm.weight"]), "an_b": stage_f32(ts[p + "attn.norm.bias"]),
        "q": stage_lin(p + "attn.q"), "kv": stage_lin(p + "attn.kv"),
        "qn_w": stage_f32(ts[p + "attn.q_norm.weight"]), "qn_b": stage_f32(ts[p + "attn.q_norm.bias"]),
        "kn_w": stage_f32(ts[p + "attn.k_norm.weight"]), "kn_b": stage_f32(ts[p + "attn.k_norm.bias"]),
        "proj": stage_lin(p + "attn.proj"),
        "mn_w": stage_f32(ts[p + "mlp.norm.weight"]), "mn_b": stage_f32(ts[p + "mlp.norm.bias"]),
        "fc": stage_lin(p + "mlp.fc"), "mproj": stage_lin(p + "mlp.proj"),
      })

    # 9. Temporal Hydra
    th_heads_s = {}
    for h in ("plan", "lead", "lead_prob", "desire_state", "action"):
      th_heads_s[h] = (
        stage_f32(ts[f"th.{h}.mlp.norm.weight"]), stage_f32(ts[f"th.{h}.mlp.norm.bias"]),
        stage_lin(f"th.{h}.mlp.c_fc"), stage_lin(f"th.{h}.mlp.c_proj"), stage_lin(f"th.{h}.final"),
        stage_f32(ts[f"th.scale.{h}"]) if f"th.scale.{h}" in ts else None,
      )

    # 10. Plan Diffusion Head (PDH)
    pdh_ctx_norm_i = stage_f32(ts["pdh.ctx_norm.weight"])
    pdh_ctx_kv_s = stage_lin("pdh.ctx_kv")
    pdh_ctx_knorm_i = stage_f32(ts["pdh.ctx_k_norm.weight"])
    pdh_mask495_i = stage_f32(ts["pdh.mask495"])
    pdh_mean495_i = stage_f32(ts["pdh.mean495"])
    pdh_std495_i = stage_f32(ts["pdh.std495"])
    pdh_inv_std495_i = stage_f32(ts["pdh.inv_std495"])
    pdh_freqs_i = stage_f32(ts["pdh.freqs"])
    pdh_chunk_pos_i = stage_f32(ts["pdh.chunk_pos"])
    pdh_expand1_i = stage_f32(ts["pdh.expand1"])
    pdh_cin0_s = stage_lin("pdh.chunk_in.0")
    pdh_cin_norm_i = stage_f32(ts["pdh.chunk_in.norm.weight"])
    pdh_cin3_s = stage_lin("pdh.chunk_in.3")
    pdh_diff_bias_i = stage_f32(ts["pdh.diff_bias"])
    pdh_layers_s = []
    for i in range(3):
      p = f"pdh.l{i}."
      pdh_layers_s.append({
        "an": stage_f32(ts[p + "attn.norm.weight"]),
        "q": stage_lin(p + "attn.q"), "kv": stage_lin(p + "attn.kv"),
        "qn": stage_f32(ts[p + "attn.q_norm.weight"]), "kn": stage_f32(ts[p + "attn.k_norm.weight"]),
        "proj": stage_lin(p + "attn.proj"),
        "mn": stage_f32(ts[p + "mlp.norm.weight"]),
        "fc": stage_lin(p + "mlp.fc"), "mproj": stage_lin(p + "mlp.proj"),
      })
    pdh_out_norm_i = stage_f32(ts["pdh.out_norm.weight"])
    pdh_out_proj_s = stage_lin("pdh.out_proj")

    # 11. plan_act_proj + zero constants
    pa_norm_w_i = stage_f32(ts["pa.norm.weight"])
    pa_norm_b_i = stage_f32(ts["pa.norm.bias"])
    pa_1_s, pa_3_s = stage_lin("pa.1"), stage_lin("pa.3")
    pa_gate_i = stage_f32(ts["pa.gate"])
    zeros_495_i = stage_f32(np.zeros(495, np.float32))
    zeros_2_i = stage_f32(np.zeros(2, np.float32))

    # Upload ONE single weight arena buffer and bind zero-FD Buffer.view() Tensors
    self._weight_arena = Tensor(ar.to_numpy(), device=device).realize()
    base_buf = self._weight_arena.uop.buffer

    def V(idx: int) -> Tensor:
      off, nb, shape, dt = views[idx]
      t = Tensor(UOp.from_buffer(base_buf.view(nb, off).allocate(), dt))
      return t.reshape(shape) if len(shape) != 1 else t

    def L(spec: tuple) -> HMXLinear:
      out_f, in_f, pad_in, pad_out, bits, w_i, s_i = spec
      return HMXLinear.from_packed(out_f, in_f, pad_in, pad_out, bits, V(w_i), V(s_i))

    self.fv_arena, self.fv_offs = V(fv_arena_i), V(fv_offs_i)
    self.gelu_erf_curve, self.gelu_tanh_curve, self.silu_curve = V(gelu_erf_i), V(gelu_tanh_i), V(silu_i)
    self.vh_se1, self.vh_se2, self.vh_head = L(vh_se1_s), L(vh_se2_s), L(vh_head_s)
    self.pp_mlp1 = (V(pp_mlp1_s[0]), V(pp_mlp1_s[1]), L(pp_mlp1_s[2]), L(pp_mlp1_s[3]))
    self.pp_mlp2 = (V(pp_mlp2_s[0]), V(pp_mlp2_s[1]), L(pp_mlp2_s[2]), L(pp_mlp2_s[3]))
    self.pp_final_fused = L(pp_fused_s)
    self.pp_pose_mlp = (V(pp_pose_mlp_s[0]), V(pp_pose_mlp_s[1]), L(pp_pose_mlp_s[2]), L(pp_pose_mlp_s[3]))
    self.pp_pose_final, self.pp_pose_scale = L(pp_pose_final_s), V(pp_pose_scale_i)
    self.ts_mlp1 = (V(ts_mlp1_s[0]), V(ts_mlp1_s[1]), L(ts_mlp1_s[2]), L(ts_mlp1_s[3]))
    self.ts_mlp2 = (V(ts_mlp2_s[0]), V(ts_mlp2_s[1]), L(ts_mlp2_s[2]), L(ts_mlp2_s[3]))
    self.map_w0, self.map_w1, self.map_w2, self.map_w3 = V(map_w0_i), V(map_w1_i), V(map_w2_i), V(map_w3_i)
    self.map_gn, self.map_zero_out = V(map_gn_i), V(map_zero_i)
    self.map_scratch = Tensor.empty(262144 + 131072, dtype=dtypes.float, device=device).realize()
    self.map_proj, self.nav_fc0, self.nav_fc1 = L(map_proj_s), L(nav_fc0_s), L(nav_fc1_s)
    self.ts_tpos_hist, self.ts_tpos_live, self.ts_spos = V(ts_tpos_hist_i), V(ts_tpos_live_i), V(ts_spos_i)
    self.ts_desire0, self.ts_desire2 = L(ts_desire0_s), L(ts_desire2_s)
    self.ts_traffic0, self.ts_traffic2 = L(ts_traffic0_s), L(ts_traffic2_s)
    self.ts_action_t0, self.ts_action_t2 = L(ts_action_t0_s), L(ts_action_t2_s)
    self.ts_nav_norm = (V(ts_nav_norm_i[0]), V(ts_nav_norm_i[1]))
    self.ts_nav1, self.ts_nav3 = L(ts_nav1_s), L(ts_nav3_s)
    self.ts_act_bias, self.ts_desire_idx = V(ts_act_bias_i), V(ts_desire_idx_i)
    self.ts_layers = [{
      "an_w": V(d["an_w"]), "an_b": V(d["an_b"]), "q": L(d["q"]), "kv": L(d["kv"]),
      "qn_w": V(d["qn_w"]), "qn_b": V(d["qn_b"]), "kn_w": V(d["kn_w"]), "kn_b": V(d["kn_b"]),
      "proj": L(d["proj"]), "mn_w": V(d["mn_w"]), "mn_b": V(d["mn_b"]), "fc": L(d["fc"]), "mproj": L(d["mproj"]),
    } for d in ts_layers_s]
    self.th_heads = {h: (V(t[0]), V(t[1]), L(t[2]), L(t[3]), L(t[4]), V(t[5]) if t[5] is not None else None) for h, t in th_heads_s.items()}
    self.pdh_ctx_norm, self.pdh_ctx_kv, self.pdh_ctx_knorm = V(pdh_ctx_norm_i), L(pdh_ctx_kv_s), V(pdh_ctx_knorm_i)
    self.pdh_mask495, self.pdh_mean495 = V(pdh_mask495_i), V(pdh_mean495_i)
    self.pdh_std495, self.pdh_inv_std495 = V(pdh_std495_i), V(pdh_inv_std495_i)
    self.pdh_freqs, self.pdh_chunk_pos, self.pdh_expand1 = V(pdh_freqs_i), V(pdh_chunk_pos_i), V(pdh_expand1_i)
    self.pdh_cin0, self.pdh_cin_norm, self.pdh_cin3 = L(pdh_cin0_s), V(pdh_cin_norm_i), L(pdh_cin3_s)
    self.pdh_diff_bias = V(pdh_diff_bias_i)
    self.pdh_layers = [{
      "an": V(d["an"]), "q": L(d["q"]), "kv": L(d["kv"]), "qn": V(d["qn"]), "kn": V(d["kn"]),
      "proj": L(d["proj"]), "mn": V(d["mn"]), "fc": L(d["fc"]), "mproj": L(d["mproj"]),
    } for d in pdh_layers_s]
    self.pdh_out_norm, self.pdh_out_proj = V(pdh_out_norm_i), L(pdh_out_proj_s)
    self.pa_norm_w, self.pa_norm_b = V(pa_norm_w_i), V(pa_norm_b_i)
    self.pa_1, self.pa_3, self.pa_gate = L(pa_1_s), L(pa_3_s), V(pa_gate_i)
    self.zeros_495, self.zeros_2 = V(zeros_495_i), V(zeros_2_i)

    # 12. Persistent DSP states (1 single scratch/state buffer? 3 small buffers is fine: total model FDs = 4!)
    self.fv_state = Tensor.empty(FASTVIT_STATE_BYTES, dtype=dtypes.uint8, device=device).realize()
    self.km_state = Tensor.empty(KMODEL_STATE_FLOATS, dtype=dtypes.float, device=device).realize()

    self._reset_jit = TinyJit(self._reset_fn)
    self._step_jit = TinyJit(self._forward)
    self.reset()

  def _reset_fn(self) -> Tensor:
    s1 = fastvit_reset(self.fv_state)
    s2 = km_state_reset(self.km_state)
    return (s1[:1].cast(dtypes.float) + s2[:1]).contiguous()

  def _mlp_gelu(self, x: Tensor, spec: tuple) -> Tensor:
    nw, nb, fc, proj = spec
    h = fc(km_layernorm(x, nw, nb))
    h = hvx_rectify(h, self.gelu_tanh_curve, name="gelu_tanh")
    return (x + proj(h)).contiguous()

  def _forward(self, pixels: Tensor, controls: Tensor, nav_map: Tensor, navigation: Tensor) -> Tensor:
    # 1. FastViT vision -> [32, 1024] float32
    fc32, _ = fastvit_forward(self.fv_state, pixels, self.fv_arena, self.fv_offs)

    # 2. Vision head: SE + GELU(erf) + head.fc -> [32, 512]
    se_mean = fc32.mean(0).contiguous()
    se_g = self.vh_se2(self.vh_se1(se_mean).relu().contiguous()).sigmoid()
    vh = hvx_rectify((fc32 * se_g).contiguous(), self.gelu_erf_curve, name="gelu_erf")
    vis = self.vh_head(vh)  # (32, 512)

    # 3. Point policy
    pm = vis.mean(0).contiguous()  # (512,)
    px = self._mlp_gelu(self._mlp_gelu(pm, self.pp_mlp1), self.pp_mlp2)
    pp_fused = self.pp_final_fused(px)
    pose = self.pp_pose_final(self._mlp_gelu(px, self.pp_pose_mlp)) * self.pp_pose_scale

    # 4. Spatial MLP1/MLP2 -> feat[32, 512]
    feat = self._mlp_gelu(self._mlp_gelu(vis, self.ts_mlp1), self.ts_mlp2)

    # 5. Map encoder & Navigation encoder
    hm, st = km_map_encoder(self.km_state, nav_map, self.map_scratch, self.map_w0, self.map_w1, self.map_w2, self.map_w3,
                            self.map_gn, self.map_zero_out)
    map_feat = self.map_proj(hm)  # (64,)
    nav_h = hvx_rectify(self.nav_fc0(navigation), self.silu_curve, name="silu")
    nav_feat = self.nav_fc1(nav_h)  # (64,)
    map_nav = Tensor.cat(map_feat, nav_feat).contiguous()  # (128,)

    # 6. State step (extract slot k history, push queues, build attn_bias[64, 320])
    desire = controls[:8].contiguous()
    traffic = controls[8:10].contiguous()
    action_t = controls[10:12].contiguous()
    st, hist_feat, hist_mn, d_k, d_live, tpos_k, attn_bias = km_state_step(
      st, feat, map_nav, desire, self.ts_desire_idx, self.ts_tpos_hist, self.ts_act_bias
    )

    # 7. Build [64, 512] input tokens
    tr_emb = self.ts_traffic2(hvx_rectify(self.ts_traffic0(traffic), self.silu_curve, name="silu"))
    at_emb = self.ts_action_t2(hvx_rectify(self.ts_action_t0(action_t), self.silu_curve, name="silu"))
    d_k_emb = self.ts_desire2(hvx_rectify(self.ts_desire0(d_k), self.silu_curve, name="silu"))
    d_l_emb = self.ts_desire2(hvx_rectify(self.ts_desire0(d_live), self.silu_curve, name="silu"))
    mn_k_emb = self.ts_nav3(hvx_rectify(self.ts_nav1(km_layernorm(hist_mn, *self.ts_nav_norm)), self.silu_curve, name="silu"))
    mn_l_emb = self.ts_nav3(hvx_rectify(self.ts_nav1(km_layernorm(map_nav, *self.ts_nav_norm)), self.silu_curve, name="silu"))
    tok_k = hist_feat + (tpos_k + d_k_emb + tr_emb + at_emb + mn_k_emb) + self.ts_spos
    tok_l = feat + (self.ts_tpos_live + d_l_emb + tr_emb + at_emb + mn_l_emb) + self.ts_spos
    x = Tensor.cat(tok_k, tok_l, dim=0).contiguous()  # (64, 512)

    # 8. 4-layer streaming KV Temporal Transformer
    for i, L in enumerate(self.ts_layers):
      xn = km_layernorm(x, L["an_w"], L["an_b"])
      q = km_layernorm(L["q"](xn).reshape(64, 8, 64).permute(1, 0, 2).contiguous(), L["qn_w"], L["qn_b"])
      kv = L["kv"](xn).reshape(64, 2, 8, 64)
      k_new = km_layernorm(kv[:, 0].permute(1, 0, 2).contiguous(), L["kn_w"], L["kn_b"])
      v_new = kv[:, 1].permute(1, 0, 2).contiguous()
      attn_o, st = km_ts_attn(st, q, k_new, v_new, attn_bias, layer=i)
      x = (x + L["proj"](attn_o)).contiguous()
      xm = km_layernorm(x, L["mn_w"], L["mn_b"])
      mh = hvx_rectify(L["fc"](xm), self.gelu_tanh_curve, name="gelu_tanh")
      x = (x + L["mproj"](mh)).contiguous()

    s_last = x[63].contiguous()  # (512,)

    # 9. Temporal hydra (plan, lead, lead_prob, desire_state)
    def run_th(name: str, inp: Tensor) -> Tensor:
      nw, nb, fc, proj, fin, sc = self.th_heads[name]
      y = fin(self._mlp_gelu(inp, (nw, nb, fc, proj)))
      return (y * sc).contiguous() if sc is not None else y

    plan_init = run_th("plan", s_last)
    lead = run_th("lead", s_last)
    lead_prob = run_th("lead_prob", s_last)
    desire_state = run_th("desire_state", s_last)

    # 10. Plan Diffusion Head (PDH)
    ctx_kv = self.pdh_ctx_kv(km_rmsnorm(x, self.pdh_ctx_norm)).reshape(64, 2, 4, 64)
    ctx_k = km_rmsnorm(ctx_kv[:, 0].permute(1, 0, 2).contiguous(), self.pdh_ctx_knorm)
    ctx_v = ctx_kv[:, 1].permute(1, 0, 2).contiguous()
    st = km_pdh_ctx_update(st, ctx_k, ctx_v)

    p0 = (plan_init[:495] - self.pdh_mean495) * self.pdh_inv_std495
    p0_m = (p0 * self.pdh_mask495).reshape(33, 15)
    ang = (p0_m[:, :, None] * self.pdh_freqs[None, None, :]).reshape(33, 120)
    feat_in = Tensor.cat(p0_m, ang.sin(), ang.cos(), self.pdh_expand1, dim=1).contiguous()  # (33, 383)
    cin_h = hvx_rectify(km_rmsnorm(self.pdh_cin0(feat_in), self.pdh_cin_norm), self.silu_curve, name="silu")
    px_d = (self.pdh_cin3(cin_h) + self.pdh_chunk_pos).pad(((0, 3), (0, 0))).contiguous()  # (36, 256)

    for i, L in enumerate(self.pdh_layers):
      pn = km_rmsnorm(px_d, L["an"])
      pq = km_rmsnorm(L["q"](pn).reshape(36, 4, 64).permute(1, 0, 2).contiguous(), L["qn"])
      pkv = L["kv"](pn).reshape(36, 2, 4, 64)
      pk_s = km_rmsnorm(pkv[:, 0].permute(1, 0, 2).contiguous(), L["kn"])
      pv_s = pkv[:, 1].permute(1, 0, 2).contiguous()
      po = km_pdh_attn(st, pq, pk_s, pv_s, self.pdh_diff_bias, layer=i)
      px_d = (px_d + L["proj"](po)).contiguous()
      pmn = km_rmsnorm(px_d, L["mn"])
      pfc = L["fc"](pmn)  # (36, 1536)
      g0 = hvx_rectify(pfc[:, :768].contiguous(), self.silu_curve, name="silu")
      px_d = (px_d + L["mproj"]((g0 * pfc[:, 768:]).contiguous())).contiguous()

    delta = self.pdh_out_proj(km_rmsnorm(px_d[:33].contiguous(), self.pdh_out_norm)).reshape(495)
    plan_norm = ((p0 + delta) * self.pdh_mask495).contiguous()
    plan_495 = plan_norm * self.pdh_std495 + self.pdh_mean495

    # 11. plan_act_proj + action
    pa_ln = (plan_norm.layernorm(eps=1e-5) * self.pa_norm_w + self.pa_norm_b).contiguous()
    pa_h = self.pa_3(hvx_rectify(self.pa_1(pa_ln), self.silu_curve, name="silu"))
    act_in = (s_last + self.pa_gate * pa_h).contiguous()
    action = run_th("action", act_in)

    # 12. Advance slot pointer in state & pack 2196 outputs
    st = km_state_advance(st)
    # Use a zero-weight dependency on st[:1] so TinyJit keeps km_state_advance in the graph
    dep = st[:1] * 0.0
    return Tensor.cat(
      pp_fused[:887],
      pose[:12],
      pp_fused[887:905],
      plan_495, self.zeros_495,
      lead[:144],
      lead_prob[:3],
      desire_state[:8],
      action[:4],
      map_feat[:64],
      nav_feat[:64],
      self.zeros_2 + dep,
    ).contiguous()

  def reset(self) -> None:
    self._reset_jit()

  def __call__(self, pixels: Tensor, controls: Tensor, nav_map: Tensor, navigation: Tensor) -> Tensor:
    return self._step_jit(pixels, controls, nav_map, navigation)
