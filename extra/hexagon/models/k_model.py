# Openpilot k-model (FastViT + streaming KV + map_encoder + navigation + Plan Diffusion Head) on Hexagon v68 DSP.
# Loads format "2" kmodel.safetensors (zero LFS change) and runs in ONLY 3 DSP kernels per frame (+ 1 prepare_next):
#   1. fastvit_forward: 16-bit HMX/HVX vision backbone (~3.4 ms)
#   2. km_map_encoder:  100% VTCM 2xHVX + 8-bit HMX NHWC map_encoder (~0.02 ms cached/zero, ~1.0 ms fresh)
#   3. km_policy_run:   single fused streaming 2xHVX + mixed 8/16-bit HMX policy engine with 8x128 KiB VTCM
#                       DMA weight prefetch ring, 8-bit KV cache, and transactional prepare_next() fast path (~4.5 ms!)
from __future__ import annotations
import struct
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.uop.ops import UOp
from extra.hexagon.layout import (
  read_safetensors, fields, WeightArena, pack_pointwise, pack_depthwise, pack_gelu_channels,
  pack_linear_f32, pack_matrix_f32, chunk_size, assemble,
)
from extra.hexagon.fastvit_ops import FASTVIT_STATE_BYTES, fastvit_reset, fastvit_forward
from extra.hexagon.kmodel_ops import (
  KMODEL_STATE_FLOATS, km_state_reset, km_map_encoder, km_policy_forward, km_prepare_next,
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
  """Openpilot k-model on Hexagon v68 DSP via tinygrad (3-kernel fused streaming architecture)."""
  def __init__(self, weights_path: str, device: str = "DSP"):
    ts, meta = read_safetensors(weights_path)
    if meta.get("format") != KMODEL_FORMAT or meta.get("kind") != "kmodel":
      raise ValueError(f"{weights_path}: format {meta.get('format')} kind {meta.get('kind')}, expected format {KMODEL_FORMAT} kind kmodel")
    self.meta, self.device = meta, device
    self.output_slices = {k: slice(*v) for k, v in meta["output_slices"].items()}

    # Pack ALL constant weights (FastViT + map_encoder + fused policy arena + meta) into ONE 128B-aligned DSP arena.
    ar = WeightArena()
    views: list[tuple[int, int, tuple[int, ...], object]] = []
    mats: list[tuple[int, int, int, int, int, int, int, int]] = []
    vecs: list[int] = []

    def stage_view(arr: np.ndarray, dt) -> int:
      a = np.ascontiguousarray(arr)
      off = ar.add(a)
      idx = len(views)
      views.append((off, a.nbytes, a.shape, dt))
      return idx

    def add_vec(arr: np.ndarray, dt=np.float32, pad32: bool = False) -> None:
      a = np.ascontiguousarray(np.asarray(arr, dt))
      if pad32:
        a = a.reshape(-1)
        pad = (-len(a)) % 32
        if pad: a = np.pad(a, (0, pad))
      vecs.append(ar.add(a))

    def add_mat_quant(q: np.ndarray, step: np.ndarray, bias: np.ndarray | None, bits: int) -> None:
      out_f, in_f = q.shape
      if bits == 8 and q.dtype == np.int16:
        w_f32 = q.astype(np.float32) * np.asarray(step, np.float32)[:, None]
        row_max = np.maximum(np.max(np.abs(w_f32), axis=1), 1e-12)
        step = (row_max / 127.0).astype(np.float32)
        q = np.clip(np.rint(w_f32 / step[:, None]), -127, 127).astype(np.int8)
      pad_in, pad_out = (-in_f) % 64, (-out_f) % 32
      qp = np.pad(q, ((0, pad_out), (0, pad_in))) if (pad_in or pad_out) else q
      sp = np.pad(np.asarray(step, np.float32), (0, pad_out), constant_values=np.float32(1e-12 / 32639)) if pad_out else np.asarray(step, np.float32)
      bp = np.zeros(out_f + pad_out, np.float32) if bias is None else np.pad(np.asarray(bias, np.float32), (0, pad_out))
      chunks, _ = pack_matrix_f32({"weight": qp, "step": sp, "bias": bp}, slot=128 << 10, planes_param=False)
      planes = 2 if qp.dtype == np.int16 else 1
      w_off = ar.add(assemble([p for c in chunks for p in c]))
      sz_off = ar.add(np.array([chunk_size(c) for c in chunks], dtype=np.uint32))
      mats.append((w_off, sz_off, len(chunks), in_f, in_f + pad_in, out_f, out_f + pad_out, planes))

    def add_mat(prefix: str, bits: int = 8) -> None:
      if prefix + ".step" in ts:
        add_mat_quant(ts[prefix + ".weight"], ts[prefix + ".step"], ts.get(prefix + ".bias"), bits=bits)
        return
      w = ts[prefix + ".weight"]
      blob, sizes, pad_in, pad_out = pack_linear_f32(w, ts.get(prefix + ".bias"), bits=bits, slot=128 << 10)
      mats.append((ar.add(blob), ar.add(sizes), len(sizes), w.shape[1], pad_in, w.shape[0], pad_out, 2 if bits == 16 else 1))

    def add_mat_cat(prefixes: tuple[str, ...], bits: int = 8) -> None:
      qs = [ts[f"{p}.weight"] for p in prefixes]
      ss = [ts[f"{p}.step"] for p in prefixes]
      bs = [ts.get(f"{p}.bias", np.zeros(ts[f"{p}.weight"].shape[0], np.float32)) for p in prefixes]
      add_mat_quant(np.concatenate(qs, axis=0), np.concatenate(ss, axis=0), np.concatenate(bs, axis=0), bits=bits)

    # 1. FastViT 16-bit vision arena + offset table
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
    fv_arena_i = stage_view(fv_ar.to_numpy(), dtypes.uint8)
    fv_offs_i = stage_view(np.array(offs, dtype=np.uint32), dtypes.uint32)

    # 2. Map encoder views (conv0 f32 + conv1/2/3 NHWC 8-bit HMX!)
    map_w0_i = stage_view(ts["map.conv0.weight"].astype(np.float32).reshape(-1), dtypes.float)
    map_w_hmx_i = []
    for idx in (1, 2, 3):
      w_nhwc = ts[f"map.conv{idx}.weight"].astype(np.float32).transpose(0, 2, 3, 1)
      blob, sizes, _, _ = pack_linear_f32(w_nhwc.reshape(w_nhwc.shape[0], -1), bias=None, bits=8, slot=512 << 10)
      assert len(sizes) == 1
      map_w_hmx_i.append(stage_view(blob, dtypes.uint8))
    gn_parts = []
    for idx in range(4):
      gn_parts.extend([ts[f"map.gn{idx}.weight"].astype(np.float32), ts[f"map.gn{idx}.bias"].astype(np.float32)])
    map_gn_i = stage_view(np.concatenate(gn_parts), dtypes.float)
    map_zero_i = stage_view(_compute_zero_map_feat(ts), dtypes.float)
    curves = np.ascontiguousarray(ts["curves"], np.float32)
    silu_map_i = stage_view(curves[256:384], dtypes.float)

    # 3. Policy Matrix Table (EXACT order matching M_* enum in kmodel_ops.py: 75 matrices!)
    # 16-bit kept on sensitive vision head, spatial/point summarizers, and final driving outputs;
    # 8-bit used on all bulk transformer/PDH/embedding weights (0.30% active-nav error, ~2x less weight bandwidth!).
    add_mat("vh.se.fc1", bits=16); add_mat("vh.se.fc2", bits=16); add_mat("vh.head.fc", bits=16)
    add_mat("pp.summarizer.mlp1.c_fc", bits=16); add_mat("pp.summarizer.mlp1.c_proj", bits=16)
    add_mat("pp.summarizer.mlp2.c_fc", bits=16); add_mat("pp.summarizer.mlp2.c_proj", bits=16)
    pp_names = ("lane_lines", "lane_lines_prob", "road_edges", "meta", "desire_pred",
                "wide_from_device_euler", "road_transform")
    add_mat_cat(tuple(f"pp.final.{h}" for h in pp_names), bits=16)
    add_mat("pp.hydra.head_mlp.pose.c_fc", bits=8); add_mat("pp.hydra.head_mlp.pose.c_proj", bits=8)
    add_mat("pp.final.pose", bits=16)
    add_mat("ts.mlp1.c_fc", bits=16); add_mat("ts.mlp1.c_proj", bits=16)
    add_mat("ts.mlp2.c_fc", bits=16); add_mat("ts.mlp2.c_proj", bits=16)
    add_mat("map.proj", bits=8); add_mat("nav.fc0", bits=8); add_mat("nav.fc1", bits=8)
    add_mat("ts.desire.0", bits=8); add_mat("ts.desire.2", bits=8)
    add_mat("ts.traffic.0", bits=8); add_mat("ts.traffic.2", bits=8)
    add_mat("ts.action_t.0", bits=8); add_mat("ts.action_t.2", bits=8)
    add_mat("ts.nav_adapter.1", bits=8); add_mat("ts.nav_adapter.3", bits=8)
    for i in range(4):
      p = f"ts.l{i}."
      add_mat_cat((p + "attn.q", p + "attn.kv"), bits=8)
      add_mat(p + "attn.proj", bits=8); add_mat(p + "mlp.fc", bits=8); add_mat(p + "mlp.proj", bits=8)
    for h, bits in (("plan", 16), ("lead", 16), ("lead_prob", 8), ("desire_state", 8), ("action", 16)):
      add_mat(f"th.{h}.mlp.c_fc", bits=bits); add_mat(f"th.{h}.mlp.c_proj", bits=bits); add_mat(f"th.{h}.final", bits=bits)
    add_mat("pdh.ctx_kv", bits=8); add_mat("pdh.chunk_in.0", bits=8); add_mat("pdh.chunk_in.3", bits=8)
    for i in range(3):
      p = f"pdh.l{i}."
      add_mat_cat((p + "attn.q", p + "attn.kv"), bits=8)
      add_mat(p + "attn.proj", bits=8); add_mat(p + "mlp.fc", bits=8); add_mat(p + "mlp.proj", bits=8)
    add_mat("pdh.out_proj", bits=16); add_mat("pa.1", bits=8); add_mat("pa.3", bits=8)
    assert len(mats) == 75

    # 4. Policy Vector Table (EXACT order matching V_* enum in kmodel_ops.py: 92 vectors!)
    add_vec(curves[0:128]); add_vec(curves[128:256]); add_vec(curves[256:384])
    add_vec(ts["pp.summarizer.mlp1.norm.weight"]); add_vec(ts["pp.summarizer.mlp1.norm.bias"])
    add_vec(ts["pp.summarizer.mlp2.norm.weight"]); add_vec(ts["pp.summarizer.mlp2.norm.bias"])
    add_vec(ts["pp.hydra.head_mlp.pose.norm.weight"]); add_vec(ts["pp.hydra.head_mlp.pose.norm.bias"])
    add_vec(ts["pp.scale.pose"], pad32=True)
    add_vec(ts["ts.mlp1.norm.weight"]); add_vec(ts["ts.mlp1.norm.bias"])
    add_vec(ts["ts.mlp2.norm.weight"]); add_vec(ts["ts.mlp2.norm.bias"])
    add_vec(ts["ts.temporal_pos_hist"]); add_vec(ts["ts.temporal_pos_live"]); add_vec(ts["ts.spatial_pos"])
    add_vec(ts["ts.nav_adapter.norm.weight"]); add_vec(ts["ts.nav_adapter.norm.bias"])
    add_vec(ts["ts.act_bias"]); add_vec(ts["ts.desire_idx"], dt=np.int32)
    for i in range(4):
      p = f"ts.l{i}."
      for k in ("attn.norm.weight", "attn.norm.bias", "attn.q_norm.weight", "attn.q_norm.bias",
                "attn.k_norm.weight", "attn.k_norm.bias", "mlp.norm.weight", "mlp.norm.bias"):
        add_vec(ts[p + k])
    for h in ("plan", "lead", "lead_prob", "desire_state", "action"):
      add_vec(ts[f"th.{h}.mlp.norm.weight"]); add_vec(ts[f"th.{h}.mlp.norm.bias"])
    for h in ("plan", "lead", "action"):
      add_vec(ts[f"th.scale.{h}"], pad32=True)
    for k in ("pdh.ctx_norm.weight", "pdh.ctx_k_norm.weight", "pdh.mask495", "pdh.mean495", "pdh.std495",
              "pdh.inv_std495", "pdh.freqs", "pdh.chunk_pos", "pdh.expand1", "pdh.chunk_in.norm.weight"):
      add_vec(ts[k])
    for i in range(3):
      p = f"pdh.l{i}."
      for k in ("attn.norm.weight", "attn.q_norm.weight", "attn.k_norm.weight", "mlp.norm.weight"):
        add_vec(ts[p + k])
    add_vec(ts["pdh.out_norm.weight"])
    add_vec(ts["pa.norm.weight"]); add_vec(ts["pa.norm.bias"]); add_vec(ts["pa.gate"], pad32=True)
    assert len(vecs) == 92

    # Pack KmPolicyMeta struct inside the same arena!
    meta_bytes = b"".join(struct.pack("<IIHHHHHH", *m) for m in mats) + struct.pack(f"<{len(vecs)}I", *vecs)
    meta_i = stage_view(np.frombuffer(meta_bytes, np.uint8), dtypes.uint8)

    # Upload ONE single weight arena buffer and bind zero-FD Buffer.view() Tensors
    self._weight_arena = Tensor(ar.to_numpy(), device=device).realize()
    base_buf = self._weight_arena.uop.buffer

    def V(idx: int) -> Tensor:
      off, nb, shape, dt = views[idx]
      t = Tensor(UOp.from_buffer(base_buf.view(nb, off).allocate(), dt))
      return t.reshape(shape) if len(shape) != 1 else t

    self.fv_arena, self.fv_offs = V(fv_arena_i), V(fv_offs_i)
    self.map_w0 = V(map_w0_i)
    self.map_w1, self.map_w2, self.map_w3 = V(map_w_hmx_i[0]), V(map_w_hmx_i[1]), V(map_w_hmx_i[2])
    self.map_gn, self.map_zero_out, self.silu_curve = V(map_gn_i), V(map_zero_i), V(silu_map_i)
    self.policy_meta = V(meta_i)

    # Persistent DSP states (3 buffers total: _weight_arena + fv_state + km_state)
    self.fv_state = Tensor.empty(FASTVIT_STATE_BYTES, dtype=dtypes.uint8, device=device).realize()
    self.km_state = Tensor.empty(KMODEL_STATE_FLOATS, dtype=dtypes.float, device=device).realize()

    self._reset_jit = TinyJit(self._reset_fn)
    self._prep_jit = TinyJit(self._prepare_next_fn)
    self._step_jit = TinyJit(self._forward)
    self.reset()

  def _reset_fn(self) -> Tensor:
    s1 = fastvit_reset(self.fv_state)
    s2 = km_state_reset(self.km_state)
    return (s1[:1].cast(dtypes.float) + s2[:1]).contiguous()

  def _prepare_next_fn(self) -> Tensor:
    return km_prepare_next(self.km_state, self._weight_arena, self.policy_meta)

  def _forward(self, pixels: Tensor, controls: Tensor, nav_map: Tensor, navigation: Tensor) -> Tensor:
    fc32, _ = fastvit_forward(self.fv_state, pixels, self.fv_arena, self.fv_offs)
    hm, st = km_map_encoder(self.km_state, nav_map, self.map_w0, self.map_w1, self.map_w2, self.map_w3,
                            self.map_gn, self.silu_curve, self.map_zero_out)
    return km_policy_forward(st, fc32, hm, controls, navigation, self._weight_arena, self.policy_meta)

  def reset(self) -> None:
    self._reset_jit()

  def prepare_next(self) -> None:
    self._prep_jit()

  def __call__(self, pixels: Tensor, controls: Tensor, nav_map: Tensor, navigation: Tensor) -> Tensor:
    return self._step_jit(pixels, controls, nav_map, navigation)
