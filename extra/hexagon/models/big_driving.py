# Openpilot Big Driving ("Impala") model written in tinygrad using Hexagon v68 HMX/HVX custom kernels + pure tinygrad policy heads.
# ConvNeXt-XL vision backbone (3, 3, 27, 3) + dual 4-layer causal Temporal Transformers + float32 Policy Heads.
# Loads the quantized layers of big.safetensors. big_layout.py packs them into 1 params Tensor + 1 weight chunks Tensor + 1 state Tensor.
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.uop.ops import UOp
from extra.hexagon.layout import read_safetensors, assemble_tensor, chunk_size
from extra.hexagon.big_layout import BigLayout, BIG_FORMAT
from extra.hexagon.ops import hvx_rectify
from extra.hexagon.big_ops import (
  BIG_STATE_BYTES,
  big_reset, big_begin_frame,
  convnext_stem, convnext_banded_stage, convnext_downsample, convnext_stage, convnext_head_pool,
  temporal_transformer,
  big_extract_features, big_head_linear,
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
  def __init__(self, weights_path:str, device:str="DSP", export:bool=False):
    ts, meta = read_safetensors(weights_path)
    if meta.get("format") != BIG_FORMAT or meta.get("kind") != "big":
      raise ValueError(f"{weights_path}: format {meta.get('format')} kind {meta.get('kind')}, expected format {BIG_FORMAT} kind big")
    self.meta, self.device = meta, device
    self.output_slices = {k: slice(*v) for k, v in meta["output_slices"].items()}
    self._weight_data: dict[str, tuple[list | np.ndarray, object]] = {}
    self._named_tensors: dict[str, Tensor] = {}

    def add_weight(name:str, data:list | np.ndarray, dt) -> Tensor:
      if export:
        nbytes = chunk_size(tuple(data)) if isinstance(data, list) else int(data.nbytes)
        t = Tensor(UOp.new_buffer(device, nbytes // dt.itemsize, dt))
        self._weight_data[name] = (data, dt)
        self._named_tensors[name] = t
        return t
      return assemble_tensor(data, device) if isinstance(data, list) else Tensor(data, device=device).realize()

    # Parameter blocks, DMA weight chunks and the chunk table in the order of the DSP program
    lay = BigLayout(ts)
    self.poff = lay.poff
    self.off_policy_off, self.on_policy_off, self.floats_off = lay.offsets

    # Unpack float32 policy head norm/scale parameters into native tinygrad Tensors
    on = lay.output_networks
    cur = 0
    def take_f32(name:str, n:int) -> Tensor:
      nonlocal cur
      t = add_weight(name, on[cur:cur + n].copy(), dtypes.float)
      cur += n
      return t
    self.mlp_norm_w, self.mlp_norm_b, self.mlp_scale = [], [], []
    self.out_scales: dict[str, Tensor] = {}
    for i, out_scale in enumerate([None, None, ("pose", 32), ("plan", 992), ("lead", 160), None, None, ("action", 32)]):
      self.mlp_norm_w.append(take_f32(f"mlp_norm_w.{i}", 512))
      self.mlp_norm_b.append(take_f32(f"mlp_norm_b.{i}", 512))
      self.mlp_scale.append(take_f32(f"mlp_scale.{i}", 1024))
      if out_scale is not None: self.out_scales[out_scale[0]] = take_f32(f"out_scale.{out_scale[0]}", out_scale[1])
    assert cur == len(on)
    self.gelu_curve = add_weight("gelu_curve", lay.gelu_curve, dtypes.float)

    table = lay.table
    self.prep_count = len(lay.prep)
    self.run_count = len(lay.run)
    params_parts, data_parts = lay.params, lay.chunks

    # Upload model weights & chunk tables once as contiguous DSP Tensors (or bind placeholders when export=True)
    self.params = add_weight("params", params_parts, dtypes.uint8)
    self.chunks = add_weight("chunks", data_parts, dtypes.uint8)
    if not export: del params_parts, data_parts
    self.table_run = add_weight("table_run", np.ascontiguousarray(table[:self.run_count].reshape(-1)), dtypes.uint32)
    self.table_prep = add_weight("table_prep", np.ascontiguousarray(table[self.run_count:].reshape(-1)), dtypes.uint32)

    # Persistent runtime state Tensor (BigState + 5-frame camera ring + 2x129 history + 8-layer KV cache)
    if export:
      self.state = Tensor(UOp.new_buffer(device, BIG_STATE_BYTES, dtypes.uint8))
      self._named_tensors["state"] = self.state
      return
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

  def _head_mlp(self, x:Tensor, s:Tensor, i:int) -> tuple[Tensor, Tensor]:
    h = (x.layernorm(eps=1e-5) * self.mlp_norm_w[i] + self.mlp_norm_b[i]).contiguous()
    h, s = big_head_linear(h, s, 512, 1024, bits=8)
    h = (hvx_rectify(h, self.gelu_curve) * self.mlp_scale[i]).contiguous()
    h, s = big_head_linear(h, s, 1024, 512, bits=8)
    return (x + h).contiguous(), s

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

    # 4. Single-Precision Policy Heads (HMX linear layers + tinygrad-generated LayerNorm, scale, residual add, and output packing)
    mean, off, on, s = big_extract_features(s)
    x, s = self._head_mlp(mean, s, 0)
    x, s = self._head_mlp(x, s, 1)
    lanes_etc, s = big_head_linear(x, s, 512, 928, bits=16)
    h, s = self._head_mlp(x, s, 2)
    pose, s = big_head_linear(h, s, 512, 32, bits=16)
    h, s = self._head_mlp(off, s, 3)
    plan, s = big_head_linear(h, s, 512, 992, bits=16)
    h, s = self._head_mlp(off, s, 4)
    lead, s = big_head_linear(h, s, 512, 160, bits=16)
    h, s = self._head_mlp(off, s, 5)
    lead_prob, s = big_head_linear(h, s, 512, 32, bits=16)
    h, s = self._head_mlp(off, s, 6)
    desire_st, s = big_head_linear(h, s, 512, 32, bits=16)
    h, s = self._head_mlp(on, s, 7)
    action, s = big_head_linear(h, s, 512, 32, bits=16)
    return Tensor.cat(
      lanes_etc[:887],
      (pose * self.out_scales["pose"])[:12],
      lanes_etc[887:905],
      (plan * self.out_scales["plan"])[:990],
      (lead * self.out_scales["lead"])[:144],
      lead_prob[:3],
      desire_st[:8],
      (action * self.out_scales["action"])[:4],
    ).contiguous()

  def reset(self) -> None:
    """Reset frame history, desire state, and KV cache for a new drive."""
    self._reset_jit()

  def prepare_next(self) -> None:
    """Precompute old-frame KV cache for the next frame during inter-frame idle time."""
    self._prep_jit()

  def __call__(self, pixels:Tensor, controls:Tensor) -> Tensor:
    return self._step_jit(pixels, controls)
