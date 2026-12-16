# Openpilot Big Driving ("Impala") model written in tinygrad using Hexagon v68 custom kernels.
# ConvNeXt-XL vision backbone (3, 3, 27, 3) + dual 4-layer causal Temporal Transformers + float32 Policy Heads.
# Loads directly from big.safetensors into 1 params Tensor + 1 weight chunks Tensor + 1 persistent state Tensor.
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from extra.hexagon.layout import (
  read_safetensors, fields, assemble,
  pack_big_pieces, pack_big_depthwise, pack_narrow_f32, pack_matrix_f32,
)
from extra.hexagon.big_ops import (
  BIG_STATE_BYTES,
  big_reset, big_begin_frame,
  convnext_stem, convnext_banded_stage, convnext_downsample, convnext_stage, convnext_head_pool,
  temporal_transformer,
  big_extract_features, big_head_mlp, big_head_linear, big_pack_outputs,
  big_prepare_next,
)

class BigDriving:
  """Openpilot Big Driving ("Impala") model on Hexagon v68 DSP via tinygrad.

  Usage:
    model = BigDriving("path/to/big.safetensors")
    model.reset()
    out = model(pixels_t, controls_t)   # pixels: uint8[393216], controls: float32[12] -> float32[2066]
    model.prepare_next()                # optional inter-frame KV cache precomputation (~5 ms -> saves ~3 ms on next frame)
  """
  def __init__(self, weights_path:str, device:str="DSP"):
    ts, meta = read_safetensors(weights_path)
    self.meta, self.device = meta, device
    self.output_slices = {k: slice(*v) for k, v in meta["output_slices"].items()}
    slot = meta["slot"]

    # Pack parameters (norms, GeLU LUTs, depthwise 7x7, encoders, policy head params) & DMA weight chunks
    params_parts, data_parts = [], []
    poff: dict[str, int] = {}
    off = 0
    for op, name in meta["program"]:
      if op in ("param", "depthwise"):
        poff[name] = off
        b = ts[name].tobytes() if op == "param" else pack_big_depthwise(fields(ts, name))
        pad = (-len(b)) % 128
        params_parts.append(b + bytes(pad))
        off += len(b) + pad
      elif op == "pieces":
        data_parts += [p for c in pack_big_pieces(fields(ts, name)) for p in c]
      elif op == "narrow":
        data_parts += [p for c in pack_narrow_f32(fields(ts, name), slot) for p in c]
      elif op == "matrix":
        data_parts += [p for c in pack_matrix_f32(fields(ts, name), slot, planes_param=False)[0] for p in c]

    self.poff = poff
    self.off_policy_off, self.on_policy_off, self.floats_off = meta["offsets"]
    self.head_base_off = poff["output_networks"]

    table = np.ascontiguousarray(ts["table"], dtype=np.uint32)
    self.prep_count = int(meta["second"])
    self.run_count = int(len(table) - self.prep_count)

    # Upload model weights & chunk tables once as contiguous DSP Tensors
    self.params = Tensor(np.frombuffer(b"".join(params_parts), np.uint8).copy(), device=device).realize()
    self.chunks = Tensor(assemble(data_parts), device=device).realize()
    self.table_run = Tensor(np.ascontiguousarray(table[:self.run_count].reshape(-1)), device=device).realize()
    self.table_prep = Tensor(np.ascontiguousarray(table[self.run_count:].reshape(-1)), device=device).realize()

    # Persistent runtime state Tensor (BigState + 5-frame camera ring + 2x129 history + 8-layer KV cache)
    self.state = Tensor.empty(BIG_STATE_BYTES, dtype=dtypes.uint8, device=device).realize()

    self._reset_jit = TinyJit(self._reset_fn)
    self._step_jit = TinyJit(self._forward)
    self._prep_jit = TinyJit(self._prepare_next_fn)
    self.reset()

  def _reset_fn(self) -> Tensor:
    return big_reset(self.state, self.params, self.floats_off)

  def _prepare_next_fn(self) -> Tensor:
    return big_prepare_next(
      self.state, self.params, self.chunks, self.table_prep,
      self.prep_count, self.off_policy_off, self.on_policy_off,
    )

  def _forward(self, pixels:Tensor, controls:Tensor) -> Tensor:
    p = self.poff
    params = self.params

    # 1. Start continuous 66 KiB DMA weight stream, launch overlapped desire/traffic/delay encoder, copy camera frame
    s = big_begin_frame(self.state, params, self.chunks, self.table_run, pixels, controls, self.run_count)

    # 2. ConvNeXt-XL Vision Backbone (3, 3, 27, 3) in 2 MiB VTCM (2xHVX + HMX + DMA overlap)
    s = convnext_stem(s, params, p["stem.1.0"])
    s = convnext_banded_stage(s, params, stage=0, param_off=p["stages.0.blocks.0.gelu"])
    s = convnext_downsample(s, params, stage=1, param_off=p["stages.1.downsample.0.0"])
    s = convnext_banded_stage(s, params, stage=1, param_off=p["stages.1.blocks.0.gelu"])
    s = convnext_downsample(s, params, stage=2, param_off=p["stages.2.downsample.0.0"])
    s = convnext_stage(s, params, stage=2, depth=27, param_off=p["stages.2.blocks.0.gelu"])
    s = convnext_downsample(s, params, stage=3, param_off=p["stages.3.downsample.0.0"])
    s = convnext_stage(s, params, stage=3, depth=3, param_off=p["stages.3.blocks.0.gelu"])
    s = convnext_head_pool(s, params, p["head.norm.0"])

    # 3. Dual 4-Layer Causal Temporal Transformers (off-policy & on-policy, automatic KV cache fast path)
    s = temporal_transformer(s, params, side=0, param_off=self.off_policy_off)
    s = temporal_transformer(s, params, side=1, param_off=self.on_policy_off)

    # 4. Single-Precision Policy Heads (HVX + streamed HMX; 1 shared MLP .so, 1 automatic HVX mode switch)
    mean, off, on, s = big_extract_features(s, params, self.head_base_off)
    x, s = big_head_mlp(mean, s)
    x, s = big_head_mlp(x, s)
    lanes_etc, s = big_head_linear(x, s, 928)
    h, s = big_head_mlp(x, s)
    pose, s = big_head_linear(h, s, 32, scaled=True)
    h, s = big_head_mlp(off, s)
    plan, s = big_head_linear(h, s, 992, scaled=True)
    h, s = big_head_mlp(off, s)
    lead, s = big_head_linear(h, s, 160, scaled=True)
    h, s = big_head_mlp(off, s)
    lead_prob, s = big_head_linear(h, s, 32)
    h, s = big_head_mlp(off, s)
    desire_st, s = big_head_linear(h, s, 32)
    h, s = big_head_mlp(on, s)
    action, s = big_head_linear(h, s, 32, scaled=True)
    return big_pack_outputs(lanes_etc, pose, plan, lead, lead_prob, desire_st, action, s)

  def reset(self) -> None:
    """Reset frame history, desire state, and KV cache for a new drive."""
    self._reset_jit()

  def prepare_next(self) -> None:
    """Precompute old-frame KV cache for the next frame during inter-frame idle time."""
    self._prep_jit()

  def __call__(self, pixels:Tensor, controls:Tensor) -> Tensor:
    return self._step_jit(pixels, controls)
