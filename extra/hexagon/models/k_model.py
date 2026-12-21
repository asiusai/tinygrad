# Openpilot k-model (FastViT + streaming KV + map_encoder + navigation + Plan Diffusion Head) on Hexagon v68 DSP.
# Loads format "2" kmodel.safetensors:
#   - FastViT 16-bit HMX/HVX vision backbone (fastvit_ops.py, multi_hvx=True)
#   - All-multi_hvx=True 2xHVX + 16-bit HMX policy, VTCM map_encoder, fused QKV streaming attention, and 33-token PDH
#     (zero tinygrad elementwise kernels, zero HVX mode switches per frame!)
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.uop.ops import UOp
from extra.hexagon.layout import (
  read_safetensors, fields, WeightArena, pack_pointwise, pack_depthwise, pack_gelu_channels,
  pack_linear_f32, pack_matrix_f32, chunk_size, assemble,
)
from extra.hexagon.fastvit_ops import FASTVIT_STATE_BYTES, fastvit_reset, fastvit_forward
from extra.hexagon.kmodel_ops import (
  KMODEL_STATE_FLOATS,
  km_hmx_linear, km_layernorm, km_rmsnorm, km_rectify, km_mean_cols, km_se_mul_gelu,
  km_state_reset, km_state_step, km_tok_build, km_extract_last,
  km_ts_attn_qkv, km_pdh_ctx_update_kv, km_pdh_embed, km_pdh_attn_qkv, km_swiglu,
  km_pdh_finish, km_pack_out, km_map_encoder,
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


class _KMLinear:
  """Zero-FD 2xHVX + HMX float32 linear layer with fused activation, residual add, and output scale."""
  def __init__(self, out_f: int, in_f: int, pad_in: int, pad_out: int, bits: int, w_chunks: Tensor, w_sizes: Tensor):
    self.out_f, self.in_f, self.pad_in, self.pad_out, self.bits = out_f, in_f, pad_in, pad_out, bits
    self.w_chunks, self.w_sizes = w_chunks, w_sizes

  def __call__(self, x: Tensor, act: int = 0, curve: Tensor | None = None,
               add_src: Tensor | None = None, scale_vec: Tensor | None = None, add_mode: int = 0) -> Tensor:
    rows = 1 if x.ndim == 1 else int(x.shape[0])
    return km_hmx_linear(x, self.w_chunks, self.w_sizes, rows, self.in_f, self.pad_in, self.out_f, self.pad_out,
                         bits=self.bits, act=act, curve=curve, add_src=add_src, scale_vec=scale_vec, add_mode=add_mode)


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

    def stage_f32_pad32(arr: np.ndarray) -> int:
      a = np.asarray(arr, np.float32).reshape(-1)
      pad = (-len(a)) % 32
      return stage(np.pad(a, (0, pad)) if pad else a, dtypes.float)

    def stage_i32(arr: np.ndarray) -> int:
      return stage(np.asarray(arr, np.int32), dtypes.int32)

    def stage_lin_quant(q: np.ndarray, step: np.ndarray, bias: np.ndarray | None = None, slot: int = 128 << 10) -> tuple:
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
      blob, sizes, pad_in, pad_out = pack_linear_f32(w, ts.get(prefix + ".bias"), bits=16, slot=128 << 10)
      return (w.shape[0], w.shape[1], pad_in, pad_out, 16, stage(blob, dtypes.uint8), stage(sizes, dtypes.uint32))

    def stage_lin_cat(prefixes: tuple[str, ...]) -> tuple:
      qs = [ts[f"{p}.weight"] for p in prefixes]
      ss = [ts[f"{p}.step"] for p in prefixes]
      bs = [ts.get(f"{p}.bias", np.zeros(ts[f"{p}.weight"].shape[0], np.float32)) for p in prefixes]
      return stage_lin_quant(np.concatenate(qs, axis=0), np.concatenate(ss, axis=0), np.concatenate(bs, axis=0))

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
    pp_fused_s = stage_lin_cat(tuple(f"pp.final.{h}" for h in pp_names))
    pp_pose_mlp_s = (stage_f32(ts["pp.hydra.head_mlp.pose.norm.weight"]), stage_f32(ts["pp.hydra.head_mlp.pose.norm.bias"]),
                     stage_lin("pp.hydra.head_mlp.pose.c_fc"), stage_lin("pp.hydra.head_mlp.pose.c_proj"))
    pp_pose_final_s = stage_lin("pp.final.pose")
    pp_pose_scale_i = stage_f32_pad32(ts["pp.scale.pose"])

    # 5. Off-policy spatial MLP1/MLP2
    ts_mlp1_s = (stage_f32(ts["ts.mlp1.norm.weight"]), stage_f32(ts["ts.mlp1.norm.bias"]),
                 stage_lin("ts.mlp1.c_fc"), stage_lin("ts.mlp1.c_proj"))
    ts_mlp2_s = (stage_f32(ts["ts.mlp2.norm.weight"]), stage_f32(ts["ts.mlp2.norm.bias"]),
                 stage_lin("ts.mlp2.c_fc"), stage_lin("ts.mlp2.c_proj"))

    # 6. Map encoder (conv0 f32 + conv1/2/3 NHWC 16-bit HMX!) & Navigation encoder
    map_w0_i = stage_f32(ts["map.conv0.weight"].reshape(-1))
    map_w_hmx_i = []
    for idx in (1, 2, 3):
      w_nhwc = ts[f"map.conv{idx}.weight"].astype(np.float32).transpose(0, 2, 3, 1)
      blob, sizes, _, _ = pack_linear_f32(w_nhwc.reshape(w_nhwc.shape[0], -1), bias=None, bits=16, slot=512 << 10)
      assert len(sizes) == 1
      map_w_hmx_i.append(stage(blob, dtypes.uint8))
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

    # 8. 4-layer Temporal Transformer (fused q+kv -> qkv!)
    ts_layers_s = []
    for i in range(4):
      p = f"ts.l{i}."
      ts_layers_s.append({
        "an_w": stage_f32(ts[p + "attn.norm.weight"]), "an_b": stage_f32(ts[p + "attn.norm.bias"]),
        "qkv": stage_lin_cat((p + "attn.q", p + "attn.kv")),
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
        stage_f32_pad32(ts[f"th.scale.{h}"]) if f"th.scale.{h}" in ts else None,
      )

    # 10. Plan Diffusion Head (PDH, 33 active tokens, fused q+kv -> qkv!)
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
    pdh_layers_s = []
    for i in range(3):
      p = f"pdh.l{i}."
      pdh_layers_s.append({
        "an": stage_f32(ts[p + "attn.norm.weight"]),
        "qkv": stage_lin_cat((p + "attn.q", p + "attn.kv")),
        "qn": stage_f32(ts[p + "attn.q_norm.weight"]), "kn": stage_f32(ts[p + "attn.k_norm.weight"]),
        "proj": stage_lin(p + "attn.proj"),
        "mn": stage_f32(ts[p + "mlp.norm.weight"]),
        "fc": stage_lin(p + "mlp.fc"), "mproj": stage_lin(p + "mlp.proj"),
      })
    pdh_out_norm_i = stage_f32(ts["pdh.out_norm.weight"])
    pdh_out_proj_s = stage_lin("pdh.out_proj")

    # 11. plan_act_proj
    pa_norm_w_i = stage_f32(ts["pa.norm.weight"])
    pa_norm_b_i = stage_f32(ts["pa.norm.bias"])
    pa_1_s, pa_3_s = stage_lin("pa.1"), stage_lin("pa.3")
    pa_gate_i = stage_f32_pad32(ts["pa.gate"])

    # Upload ONE single weight arena buffer and bind zero-FD Buffer.view() Tensors
    self._weight_arena = Tensor(ar.to_numpy(), device=device).realize()
    base_buf = self._weight_arena.uop.buffer

    def V(idx: int) -> Tensor:
      off, nb, shape, dt = views[idx]
      t = Tensor(UOp.from_buffer(base_buf.view(nb, off).allocate(), dt))
      return t.reshape(shape) if len(shape) != 1 else t

    def L(spec: tuple) -> _KMLinear:
      out_f, in_f, pad_in, pad_out, bits, w_i, s_i = spec
      return _KMLinear(out_f, in_f, pad_in, pad_out, bits, V(w_i), V(s_i))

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
    self.map_w0 = V(map_w0_i)
    self.map_w1, self.map_w2, self.map_w3 = V(map_w_hmx_i[0]), V(map_w_hmx_i[1]), V(map_w_hmx_i[2])
    self.map_gn, self.map_zero_out = V(map_gn_i), V(map_zero_i)
    self.map_proj, self.nav_fc0, self.nav_fc1 = L(map_proj_s), L(nav_fc0_s), L(nav_fc1_s)
    self.ts_tpos_hist, self.ts_tpos_live, self.ts_spos = V(ts_tpos_hist_i), V(ts_tpos_live_i), V(ts_spos_i)
    self.ts_desire0, self.ts_desire2 = L(ts_desire0_s), L(ts_desire2_s)
    self.ts_traffic0, self.ts_traffic2 = L(ts_traffic0_s), L(ts_traffic2_s)
    self.ts_action_t0, self.ts_action_t2 = L(ts_action_t0_s), L(ts_action_t2_s)
    self.ts_nav_norm = (V(ts_nav_norm_i[0]), V(ts_nav_norm_i[1]))
    self.ts_nav1, self.ts_nav3 = L(ts_nav1_s), L(ts_nav3_s)
    self.ts_act_bias, self.ts_desire_idx = V(ts_act_bias_i), V(ts_desire_idx_i)
    self.ts_layers = [{
      "an_w": V(d["an_w"]), "an_b": V(d["an_b"]), "qkv": L(d["qkv"]),
      "qn_w": V(d["qn_w"]), "qn_b": V(d["qn_b"]), "kn_w": V(d["kn_w"]), "kn_b": V(d["kn_b"]),
      "proj": L(d["proj"]), "mn_w": V(d["mn_w"]), "mn_b": V(d["mn_b"]), "fc": L(d["fc"]), "mproj": L(d["mproj"]),
    } for d in ts_layers_s]
    self.th_heads = {h: (V(t[0]), V(t[1]), L(t[2]), L(t[3]), L(t[4]), V(t[5]) if t[5] is not None else None) for h, t in th_heads_s.items()}
    self.pdh_ctx_norm, self.pdh_ctx_kv, self.pdh_ctx_knorm = V(pdh_ctx_norm_i), L(pdh_ctx_kv_s), V(pdh_ctx_knorm_i)
    self.pdh_mask495, self.pdh_mean495 = V(pdh_mask495_i), V(pdh_mean495_i)
    self.pdh_std495, self.pdh_inv_std495 = V(pdh_std495_i), V(pdh_inv_std495_i)
    self.pdh_freqs, self.pdh_chunk_pos, self.pdh_expand1 = V(pdh_freqs_i), V(pdh_chunk_pos_i), V(pdh_expand1_i)
    self.pdh_cin0, self.pdh_cin_norm, self.pdh_cin3 = L(pdh_cin0_s), V(pdh_cin_norm_i), L(pdh_cin3_s)
    self.pdh_layers = [{
      "an": V(d["an"]), "qkv": L(d["qkv"]),
      "qn": V(d["qn"]), "kn": V(d["kn"]),
      "proj": L(d["proj"]), "mn": V(d["mn"]), "fc": L(d["fc"]), "mproj": L(d["mproj"]),
    } for d in pdh_layers_s]
    self.pdh_out_norm, self.pdh_out_proj = V(pdh_out_norm_i), L(pdh_out_proj_s)
    self.pa_norm_w, self.pa_norm_b = V(pa_norm_w_i), V(pa_norm_b_i)
    self.pa_1, self.pa_3, self.pa_gate = L(pa_1_s), L(pa_3_s), V(pa_gate_i)

    # 12. Persistent DSP states (3 buffers total: _weight_arena + fv_state + km_state)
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
    h = fc(km_layernorm(x, nw, nb), act=2, curve=self.gelu_tanh_curve)
    return proj(h, add_src=x, add_mode=1)

  def _forward(self, pixels: Tensor, controls: Tensor, nav_map: Tensor, navigation: Tensor) -> Tensor:
    # 1. FastViT vision -> [32, 1024] float32 (2xHVX + HMX in 2 MiB VTCM)
    fc32, _ = fastvit_forward(self.fv_state, pixels, self.fv_arena, self.fv_offs)

    # 2. Vision head: SE + GELU(erf) + head.fc -> [32, 512]
    se_mean = km_mean_cols(fc32)
    se_logits = self.vh_se2(self.vh_se1(se_mean, act=1))
    vh = km_se_mul_gelu(fc32, se_logits, self.gelu_erf_curve)
    vis = self.vh_head(vh)  # (32, 512)

    # 3. Point policy
    pm = km_mean_cols(vis)  # (512,)
    px = self._mlp_gelu(self._mlp_gelu(pm, self.pp_mlp1), self.pp_mlp2)
    pp_fused = self.pp_final_fused(px)
    pose = self.pp_pose_final(self._mlp_gelu(px, self.pp_pose_mlp), scale_vec=self.pp_pose_scale)

    # 4. Spatial MLP1/MLP2 -> feat[32, 512]
    feat = self._mlp_gelu(self._mlp_gelu(vis, self.ts_mlp1), self.ts_mlp2)

    # 5. Map encoder (100% VTCM 2xHVX + 16-bit HMX!) & Navigation encoder
    hm, st = km_map_encoder(self.km_state, nav_map, self.map_w0, self.map_w1, self.map_w2, self.map_w3,
                            self.map_gn, self.silu_curve, self.map_zero_out)
    map_feat = self.map_proj(hm)  # (64,)
    nav_feat = self.nav_fc1(self.nav_fc0(navigation, act=2, curve=self.silu_curve))  # (64,)

    # 6. State step (ring buffers + batched [d_k, d_live] & [hist_mn, map_nav])
    st, hist_feat, d_both, mn_both, tpos_k, traffic, action_t = km_state_step(
      st, feat, map_feat, nav_feat, controls, self.ts_desire_idx, self.ts_tpos_hist
    )

    # 7. Batched embeddings & fused [64, 512] token builder
    tr_emb = self.ts_traffic2(self.ts_traffic0(traffic, act=2, curve=self.silu_curve))
    at_emb = self.ts_action_t2(self.ts_action_t0(action_t, act=2, curve=self.silu_curve))
    d_emb = self.ts_desire2(self.ts_desire0(d_both, act=2, curve=self.silu_curve))  # (2, 512)
    mn_emb = self.ts_nav3(self.ts_nav1(km_layernorm(mn_both, *self.ts_nav_norm), act=2, curve=self.silu_curve))  # (2, 512)
    x = km_tok_build(hist_feat, feat, tpos_k, self.ts_tpos_live, self.ts_spos, tr_emb, at_emb, d_emb, mn_emb)

    # 8. 4-layer fused QKV streaming KV Temporal Transformer (3-buffer pipelined 2xHVX + HMX, exact masked-slot skip!)
    for i, L in enumerate(self.ts_layers):
      qkv = L["qkv"](km_layernorm(x, L["an_w"], L["an_b"]))  # (64, 1536)
      attn_o, st = km_ts_attn_qkv(st, qkv, L["qn_w"], L["qn_b"], L["kn_w"], L["kn_b"], self.ts_act_bias, layer=i)
      x = L["proj"](attn_o, add_src=x, add_mode=1)
      mh = L["fc"](km_layernorm(x, L["mn_w"], L["mn_b"]), act=2, curve=self.gelu_tanh_curve)
      x = L["mproj"](mh, add_src=x, add_mode=1)

    s_last = km_extract_last(x)  # (512,)

    # 9. Temporal hydra (plan, lead, lead_prob, desire_state)
    def run_th(name: str, inp: Tensor) -> Tensor:
      nw, nb, fc, proj, fin, sc = self.th_heads[name]
      return fin(self._mlp_gelu(inp, (nw, nb, fc, proj)), scale_vec=sc)

    plan_init = run_th("plan", s_last)
    lead = run_th("lead", s_last)
    lead_prob = run_th("lead_prob", s_last)
    desire_state = run_th("desire_state", s_last)

    # 10. Plan Diffusion Head (PDH, 33 active tokens, fused QKV + 3-buffer pipelined 2xHVX + HMX!)
    ctx_kv = self.pdh_ctx_kv(km_rmsnorm(x, self.pdh_ctx_norm))  # (64, 512)
    st = km_pdh_ctx_update_kv(st, ctx_kv, self.pdh_ctx_knorm)

    p0, feat_in = km_pdh_embed(plan_init, self.pdh_mean495, self.pdh_inv_std495, self.pdh_mask495, self.pdh_freqs, self.pdh_expand1)
    cin_h = km_rectify(km_rmsnorm(self.pdh_cin0(feat_in), self.pdh_cin_norm), self.silu_curve, name="km_silu")
    px_d = self.pdh_cin3(cin_h, add_src=self.pdh_chunk_pos, add_mode=1)  # (33, 256)

    for i, L in enumerate(self.pdh_layers):
      pqkv = L["qkv"](km_rmsnorm(px_d, L["an"]))  # (33, 768)
      po = km_pdh_attn_qkv(st, pqkv, L["qn"], L["kn"], layer=i)
      px_d = L["proj"](po, add_src=px_d, add_mode=1)
      pfc = L["fc"](km_rmsnorm(px_d, L["mn"]))  # (33, 1536)
      px_d = L["mproj"](km_swiglu(pfc, self.silu_curve), add_src=px_d, add_mode=1)

    delta = self.pdh_out_proj(km_rmsnorm(px_d, self.pdh_out_norm))  # (33, 15)
    plan_495, pa_ln = km_pdh_finish(p0, delta, self.pdh_mask495, self.pdh_std495, self.pdh_mean495, self.pa_norm_w, self.pa_norm_b)

    # 11. plan_act_proj + action (fused pa_3 + pa_gate * pa_h + s_last!)
    act_in = self.pa_3(self.pa_1(pa_ln, act=2, curve=self.silu_curve), add_src=s_last, scale_vec=self.pa_gate, add_mode=3)
    action = run_th("action", act_in)

    # 12. Pack all 2196 outputs & advance state slot pointer in one kernel
    return km_pack_out(st, pp_fused, pose, plan_495, lead, lead_prob, desire_state, action, map_feat, nav_feat)

  def reset(self) -> None:
    self._reset_jit()

  def __call__(self, pixels: Tensor, controls: Tensor, nav_map: Tensor, navigation: Tensor) -> Tensor:
    return self._step_jit(pixels, controls, nav_map, navigation)
