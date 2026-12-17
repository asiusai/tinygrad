# Openpilot Driver Monitoring model written in tinygrad using Hexagon v68 HMX/HVX custom kernels + pure tinygrad head ops.
# Loads weights directly from monitoring.safetensors into 1 arena + 1 DMA stream and compiles into 1 HCQ2 batch.
from __future__ import annotations
import numpy as np
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.uop.ops import UOp
from extra.hexagon.layout import (
  read_safetensors, fields, assemble_tensor, chunk_size, WeightArena,
  pack_pointwise, pack_depthwise, pack_gelu_channels, pack_matrix_f32,
)
from extra.hexagon.ops import hvx_rectify
from extra.hexagon.dm_ops import (
  dm_camera_stem, dm_conv3x3_s2_gelu, dm_pw_gelu, dm_inverted_block,
  dm_final_pool, dm_head_stream_start, dm_head_linear_stream,
)

DM_FORMAT = "2"
DM_SLOT = 512 << 10  # one memory slot of the weight stream of the output networks

# Inverted-bottleneck backbone architecture: (name, start_k, wide_tiles, mid_k, stride, out_tiles, residual)
DM_BLOCKS = [
  ("s2.b0", 5,  6, 5, 2, 3, False),
  ("s2.b1", 0,  6, 3, 1, 3, True),
  ("s2.b2", 0,  6, 3, 1, 3, True),
  ("s2.b3", 0,  6, 3, 1, 3, True),
  ("s2.b4", 0,  6, 3, 1, 3, True),
  ("s2.b5", 3, 12, 0, 1, 3, True),
  ("s3.b0", 3, 18, 3, 2, 4, False),
  ("s3.b1", 5, 16, 5, 1, 4, True),
  ("s3.b2", 0, 16, 5, 1, 4, True),
  ("s3.b3", 0, 12, 5, 1, 4, True),
  ("s3.b4", 0, 16, 3, 1, 4, True),
  ("s3.b5", 0, 16, 3, 1, 4, True),
]

DM_HEAD_LAYERS = [
  "_vision._backbone.conv_head",
  "_vision._backbone.classifier",
  "heads.0.1",
  "heads.1.0",
  "heads.2.0",
  "heads.3",
]

class DriverMonitoring:
  """Openpilot Driver Monitoring model on Hexagon v68 DSP via tinygrad."""
  def __init__(self, weights_path:str, device:str="DSP", export:bool=False):
    ts, meta = read_safetensors(weights_path)
    if meta.get("format") != DM_FORMAT or meta.get("kind") != "monitoring":
      raise ValueError(f"{weights_path}: format {meta.get('format')} kind {meta.get('kind')}, expected format {DM_FORMAT} kind monitoring")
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

    ar = WeightArena()

    # Shared LUT tables
    self.tbl_off = ar.add(ts["gelu_table"])
    self.gelu_curve = add_weight("gelu_curve", np.ascontiguousarray(ts["curves"][128:256], np.float32), dtypes.float)

    # Stem layers (a0..a4)
    self.a0_pw_off = ar.add(pack_pointwise(fields(ts, "a0")))
    self.a0_gelu_off = ar.add(pack_gelu_channels(fields(ts, "a0_gelu")))
    self.a1_pad_off = ar.add(ts["a1_input_zero"])
    self.a1_pw_off = ar.add(pack_pointwise(fields(ts, "a1")))
    self.a1_gelu_off = ar.add(pack_gelu_channels(fields(ts, "a1_gelu")))
    self.a2_pw_off = ar.add(pack_pointwise(fields(ts, "a2")))
    self.a2_gelu_off = ar.add(pack_gelu_channels(fields(ts, "a2_gelu")))
    self.a3_pad_off = ar.add(ts["a3_input_zero"])
    self.a3_pw_off = ar.add(pack_pointwise(fields(ts, "a3")))
    self.a3_gelu_off = ar.add(pack_gelu_channels(fields(ts, "a3_gelu")))
    self.a4_pw_off = ar.add(pack_pointwise(fields(ts, "a4")))
    self.a4_gelu_off = ar.add(pack_gelu_channels(fields(ts, "a4_gelu")))

    # 12 inverted-bottleneck blocks
    self.blocks = []
    for name, start_k, wide_ch, mid_k, stride, out_ch, residual in DM_BLOCKS:
      self.blocks.append({
        "cfg": (start_k, wide_ch, mid_k, stride, out_ch, residual),
        "start_off": ar.add(pack_depthwise(fields(ts, f"{name}.start"))) if start_k else 0,
        "exp_off": ar.add(pack_pointwise(fields(ts, f"{name}.exp"))),
        "exp_gelu_off": ar.add(pack_gelu_channels(fields(ts, f"{name}.exp_gelu"))),
        "mid_off": ar.add(pack_depthwise(fields(ts, f"{name}.mid"))) if mid_k else 0,
        "mid_gelu_off": ar.add(pack_gelu_channels(fields(ts, f"{name}.mid_gelu"))) if mid_k else 0,
        "out_off": ar.add(pack_pointwise(fields(ts, f"{name}.out"))),
      })

    # Final conv + pool params
    self.last_pw_off = ar.add(pack_pointwise(fields(ts, "last")))
    self.last_gelu_off = ar.add(pack_gelu_channels(fields(ts, "last_gelu")))
    hi = fields(ts, "head.inputs")
    self.pool_steps_off = ar.add(np.ascontiguousarray(hi["0"], np.float32))
    self.pool_zero_off = ar.add(np.ascontiguousarray(hi["1"], np.float32))
    angles = np.ascontiguousarray(hi["2"], np.float32)
    self.ang_mean = add_weight("ang_mean", angles[:3].copy(), dtypes.float)
    self.ang_inv_std = add_weight("ang_inv_std", angles[3:6].copy(), dtypes.float)
    self.arena = add_weight("arena", ar.to_numpy(), dtypes.uint8)

    # Float32 head weights packed into one continuous DMA stream (3 x 512 KiB VTCM ring)
    chunks, self.head_bits = [], []
    for name in DM_HEAD_LAYERS:
      f = fields(ts, name)
      self.head_bits.append(16 if f["weight"].dtype == np.int16 else 8)
      c, _ = pack_matrix_f32(f, slot=DM_SLOT, planes_param=False)
      chunks += c
    self.head_sizes = add_weight("head_sizes", np.array([chunk_size(c) for c in chunks], dtype=np.uint32), dtypes.uint32)
    self.head_chunks = add_weight("head_chunks", [p for c in chunks for p in c], dtypes.uint8)
    self.head_chunk_count = len(chunks)

    if not export: self._step = TinyJit(self._forward)

  def _forward(self, cam:Tensor, pixels:Tensor) -> Tensor:
    ar = self.arena
    # 1. VTCM Stem (2xHVX + HMX)
    s = dm_camera_stem(cam, pixels, ar, self.a0_pw_off, self.a0_gelu_off, self.tbl_off)
    s = dm_conv3x3_s2_gelu(s, ar, self.a1_pad_off, self.a1_pw_off, self.a1_gelu_off, self.tbl_off, 0, 11520, 14400, 120, 192, 1, 3)
    s = dm_pw_gelu(s, ar, self.a2_pw_off, self.a2_gelu_off, self.tbl_off, 11520, 0, 2880, 3008, 180, 1, 1, by_sites=1)
    s = dm_conv3x3_s2_gelu(s, ar, self.a3_pad_off, self.a3_pw_off, self.a3_gelu_off, self.tbl_off, 0, 2880, 5040, 60, 96, 3, 10)
    s = dm_pw_gelu(s, ar, self.a4_pw_off, self.a4_gelu_off, self.tbl_off, 2880, 0, 11520, 11904, 45, 3, 2, by_sites=1)

    # 2. 12 Inverted-Bottleneck Blocks (VTCM ping-pong between offset 0 and 9600)
    x_off, next_off = 0, 9600
    h, w, padded, ch = 30, 45, 48, 2
    for blk in self.blocks:
      start_k, wide_ch, mid_k, stride, out_ch, residual = blk["cfg"]
      s = dm_inverted_block(
        s, ar, blk["start_off"], blk["exp_off"], blk["exp_gelu_off"], blk["mid_off"], blk["mid_gelu_off"], blk["out_off"],
        self.tbl_off, x_off, next_off, h, w, padded, ch, start_k, wide_ch, mid_k, stride, out_ch, residual,
      )
      if mid_k and stride == 2: h, w, padded = (h + 1) // 2, (w + 1) // 2, padded // 2
      ch = out_ch
      x_off, next_off = next_off, x_off

    # 3. Final pointwise + global average pool -> float32[960]
    feat = dm_final_pool(s, ar, self.last_pw_off, self.last_gelu_off, self.tbl_off, self.pool_steps_off, self.pool_zero_off, x_off)

    # 4. Float32 Head (HMX linear layers + tinygrad-generated glue/activations)
    ws = dm_head_stream_start(feat, self.head_chunks, self.head_sizes, self.head_chunk_count)
    h1, ws = dm_head_linear_stream(feat, ws, 960, 1280, bits=self.head_bits[0])
    h1 = hvx_rectify(h1, self.gelu_curve)
    emb, ws = dm_head_linear_stream(h1, ws, 1280, 512, bits=self.head_bits[1])
    cal = (cam[5432:5444].bitcast(dtypes.float) - self.ang_mean) * self.ang_inv_std
    x = Tensor.cat(emb, cal).pad(((0, 61),)).contiguous()
    x, ws = dm_head_linear_stream(x, ws, 576, 832, bits=self.head_bits[2])
    x = x.relu().contiguous()
    x, ws = dm_head_linear_stream(x, ws, 832, 544, bits=self.head_bits[3])
    x = x.relu().pad(((0, 32),)).contiguous()
    x, ws = dm_head_linear_stream(x, ws, 576, 320, bits=self.head_bits[4])
    x = x.relu().contiguous()
    logits, ws = dm_head_linear_stream(x, ws, 320, 64, bits=self.head_bits[5])
    return Tensor.cat(logits[:41], emb).contiguous()

  def __call__(self, cam:Tensor, pixels:Tensor) -> Tensor:
    return self._step(cam, pixels)
