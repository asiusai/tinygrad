# Hexagon v68 HMX/HVX weight tile packing and safetensors loader.
# Supports both standalone float32 linear layers (for arbitrary tinygrad models) and openpilot NPU safetensors models.
from __future__ import annotations
import json, mmap
import numpy as np

DTYPES = {"I8": np.int8, "U8": np.uint8, "I16": np.int16, "U16": np.uint16, "I32": np.int32, "U32": np.uint32,
          "I64": np.int64, "F32": np.float32, "F64": np.float64}

def read_safetensors(path:str) -> tuple[dict[str, np.ndarray], dict]:
  """Read a safetensors file into (tensors, json_metadata) using zero-copy mmap views."""
  with open(path, "rb") as f:
    if f.read(41) == b"version https://git-lfs.github.com/spec/v":
      raise ValueError(f"{path} is a Git LFS pointer; pull LFS weights first")
    f.seek(0)
    data = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
  size = int.from_bytes(data[:8], "little")
  header = json.loads(data[8:8 + size])
  metadata = {k: json.loads(v) for k, v in header.pop("__metadata__", {}).items()}
  tensors = {}
  for name, t in header.items():
    start, end = t["data_offsets"]
    dt = np.dtype(DTYPES[t["dtype"]])
    tensors[name] = np.frombuffer(data, dt, (end - start) // dt.itemsize, 8 + size + start).reshape(t["shape"])
  return tensors, metadata

def fields(tensors:dict[str, np.ndarray], name:str) -> dict[str, np.ndarray]:
  prefix = name + "."
  return {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}

def weight_tiles(w:np.ndarray) -> np.ndarray:
  """Pack (out, in) int8 weights into HMX 32x32 tile layout: byte (k//4)*128 + c*4 + (k%4)."""
  out, inputs = w.shape
  words = np.ascontiguousarray(w, np.int8).view(np.int32)
  return words.reshape(out // 32, 32, inputs // 32, 8).transpose(0, 2, 3, 1).reshape(out // 32, inputs // 32, 256).view(np.int8)

def halves(values) -> np.ndarray:
  """Pack channel parameters as halfword vectors: 32 channels, each repeated for two sites."""
  return np.repeat(np.asarray(values).reshape(-1, 32), 2, 1).astype(np.int64).astype(np.uint16)

def scale_word(value:np.ndarray) -> np.ndarray:
  """Encode HMX bias scale word: out = floor(sum * 2^(e-15) * (1 + m/1024) / 512)."""
  value = value * 512
  e = np.floor(np.log2(value))
  m = np.round((value / 2**e - 1) * 1024)
  e, m = np.where(m == 1024, e + 1, e), np.where(m == 1024, 0, m)
  if not np.all((m >= 0) & (e + 15 >= 0) & (e + 15 < 32)):
    raise ValueError("Scale word out of Hexagon HMX range")
  return ((e + 15).astype(np.uint32) << 10) | m.astype(np.uint32)

def split_i16(q:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Split int16/int64 weights into signed byte planes: q = 256*high + low."""
  low = (q + 128) % 256 - 128
  return (q - low) // 256, low

def chunk_size(chunk:tuple) -> int:
  return sum(p.nbytes if isinstance(p, np.ndarray) else len(p) for p in chunk)

def assemble(parts:list, out:np.ndarray|None=None) -> np.ndarray:
  if out is None: out = np.empty(chunk_size(tuple(parts)), np.uint8)
  at = 0
  for p in parts:
    data = p.reshape(-1).view(np.uint8) if isinstance(p, np.ndarray) else np.frombuffer(p, np.uint8)
    out[at:at + len(data)] = data
    at += len(data)
  return out

def assemble_tensor(parts:list, device:str):
  """Assemble packed weight parts directly into a host-mapped device Tensor (avoids 2x peak RAM copy)."""
  from tinygrad import Tensor, dtypes
  n = chunk_size(tuple(parts))
  t = Tensor.empty(n, dtype=dtypes.uint8, device=device).realize()
  if (host:=t._buffer()._storage.host) is not None:
    assemble(parts, np.frombuffer(host.mv, np.uint8, n))
    return t
  return Tensor(assemble(parts), device=device).realize()

class WeightArena:
  """Pack many 128-byte-aligned layer weight blobs into one contiguous DSP Tensor (1 MEM_MAP + 1 HCQ extern)."""
  def __init__(self): self._parts: list[bytes] = []; self._off = 0
  def add(self, data:bytes|np.ndarray) -> int:
    raw = np.ascontiguousarray(data).view(np.uint8).tobytes() if isinstance(data, np.ndarray) else bytes(data)
    off = self._off
    pad = (-len(raw)) % 128
    self._parts.append(raw + bytes(pad))
    self._off += len(raw) + pad
    return off
  def to_numpy(self) -> np.ndarray: return np.frombuffer(b"".join(self._parts), np.uint8).copy()

# ***** Standalone float32 Linear packing for general tinygrad HMX use *****

def pack_linear_f32(weight:np.ndarray, bias:np.ndarray|None=None, bits:int=16, slot:int=512 << 10) -> tuple[np.ndarray, np.ndarray, int, int]:
  """Quantize and pack a float32 weight matrix (out, in) and optional bias (out,) for hmx_linear().
  Pads in_features to a multiple of 64 and out_features to a multiple of 32.
  Returns (packed_chunks_u8, chunk_sizes_u32, padded_in, padded_out)."""
  assert bits in (8, 16)
  w = np.asarray(weight, np.float32)
  out_f, in_f = w.shape
  pad_in = (-in_f) % 64
  pad_out = (-out_f) % 32
  if pad_in or pad_out: w = np.pad(w, ((0, pad_out), (0, pad_in)))
  b = np.zeros(out_f + pad_out, np.float32) if bias is None else np.pad(np.asarray(bias, np.float32), (0, pad_out))
  limit = 32639 if bits == 16 else 127
  row_max = np.maximum(np.max(np.abs(w), axis=1), 1e-12)
  step = (row_max / limit).astype(np.float32)
  q = np.clip(np.rint(w / step[:, None]), -limit, limit).astype(np.int16 if bits == 16 else np.int8)
  chunks, _ = pack_matrix_f32({"weight": q, "step": step, "bias": b}, slot=slot, planes_param=False)
  sizes = np.array([chunk_size(c) for c in chunks], dtype=np.uint32)
  blob = assemble([p for c in chunks for p in c])
  return blob, sizes, in_f + pad_in, out_f + pad_out

# ***** Small / Driver Monitoring layer packers *****

def pack_pointwise(t:dict[str, np.ndarray]) -> bytes:
  planes = []
  for x in split_i16(t["weight"].astype(np.int64)):
    x = x.reshape(len(x), -1)
    if "order" in t: x = np.where(t["order"] >= 0, x[:, t["order"]], 0)
    planes.append(weight_tiles(np.pad(x, ((0, 0), (0, -x.shape[1] % 64)))))
  m = t["multiplier"]
  words = [scale_word(m * 256), t["offset_high"].astype(np.uint32), scale_word(m), t["offset_low"].astype(np.uint32)]
  return np.stack(words).reshape(4, -1, 32).transpose(1, 0, 2).astype(np.uint32).tobytes() + np.stack(planes, 1).tobytes()

def depthwise_order(channels:int, outputs:int) -> np.ndarray:
  times = outputs // channels
  return np.arange(outputs) if times == 1 else np.arange(outputs).reshape(-1, 32, times).transpose(0, 2, 1).reshape(-1)

def pack_depthwise(t:dict[str, np.ndarray]) -> bytes:
  q, zero_in = t["weight"], t["zero"]
  times, size = len(q) // len(zero_in), q.shape[-1]
  order = depthwise_order(len(zero_in), len(q))
  q = q[order].astype(np.int64)
  zero = np.repeat(zero_in - 32768, times)[order]
  bias = t["bias"][order] - q.sum((1, 2)) * zero
  head = np.stack([bias.reshape(-1, 32).astype(np.int32), t["shift"][order].reshape(-1, 32).astype(np.int32), halves(zero).view(np.int32)], 1)
  side = (1, 0) if size // 2 % 2 else (0, 1)
  pairs = [np.pad(q, ((0, 0), (0, 0), s)).reshape(-1, 32, size, (size + 1) // 2, 2).transpose(0, 2, 3, 1, 4) for s in (side, side[::-1])]
  return head.tobytes() + np.stack(pairs, 2).astype(np.int16).tobytes()

def pack_gelu_channels(t:dict[str, np.ndarray]) -> bytes:
  return np.stack([halves(t[k]) for k in ("limit", "shift", "gain", "size", "zero")], 1).tobytes()

def pack_matrix_f32(t:dict[str, np.ndarray], slot:int, planes_param:bool=True) -> tuple[list[tuple], list[np.ndarray]]:
  q = t["weight"].astype(np.int64)
  nt, kt = q.shape[0] // 32, q.shape[1] // 32
  if t["weight"].dtype == np.int16:
    high, low = split_i16(q)
    scale, planes = t["step"] * np.float32(256), [weight_tiles(high), weight_tiles(low)]
  else:
    high, low, scale, planes = q, np.zeros_like(q), t["step"], [weight_tiles(q)]
  def words(e, b):
    return np.stack([np.full(len(q), e << 10, np.int64), b], 1).reshape(nt, 32, 2).transpose(0, 2, 1)
  sets = [words(7, -128 * high.sum(1) + (1 << 24)), words(16, -128 * high.sum(1)), words(11, -128 * low.sum(1) + (1 << 20))]
  tail = np.concatenate([np.concatenate(sets, 1).astype(np.int32).reshape(nt, -1).view(np.float32),
                         scale.astype(np.float32).reshape(nt, 32), t["bias"].astype(np.float32).reshape(nt, 32)], 1)
  tiles = np.stack(planes, 1).reshape(nt, -1)
  per = slot // (kt * 1024 * len(planes) + 1024)
  chunks = [(tiles[i:i + per], tail[i:i + per]) for i in range(0, nt, per)]
  return chunks, ([np.float32(len(planes))] if planes_param else [])

def pack_narrow_f32(t:dict[str, np.ndarray], slot:int) -> list[tuple]:
  q = t["weight"].astype(np.int64)
  nt, kt = q.shape[0] // 32, q.shape[1] // 32
  def words(e, b):
    return np.stack([np.full(len(q), e << 10, np.int64), b.astype(np.int64)], 1).reshape(nt, 32, 2).transpose(0, 2, 1)
  sets = [words(7, -128 * q.sum(1) + (1 << 24)), words(16, -128 * q.sum(1)), words(0, 0 * t["step"])]
  tail = np.concatenate([np.concatenate(sets, 1).astype(np.int32).reshape(nt, -1).view(np.float32),
                         t["step"].astype(np.float32).reshape(nt, 32), t["bias"].astype(np.float32).reshape(nt, 32)], 1)
  planes = weight_tiles(q).reshape(nt, -1)
  per = slot // (kt * 1024 + 1024)
  return [(planes[i:i + per], tail[i:i + per]) for i in range(0, nt, per)]

# ***** Big Driving (ConvNeXt-XL + Temporal Transformer + Policy Heads) packers *****

def pack_big_pieces(t:dict[str, np.ndarray]) -> list[tuple]:
  if "weight_low" in t:
    hi, lo, columns = t["weight_high"], t["weight_low"], t["weight_high"].shape[1]
    q = np.stack([hi.reshape(-1, 32, columns), lo.reshape(-1, 32, columns)], 1).reshape(-1, columns)
    def turn(a, b):
      return np.stack([np.asarray(a).reshape(-1, 32), np.asarray(b).reshape(-1, 32)], 1).reshape(-1)
    e, m, b = turn(t["exponent"], t["exponent"] - 8), turn(t["mantissa"], t["mantissa"]), turn(t["bias"], t["bias_low"])
  else:
    q, e, m, b = t["weight"], t["exponent"], t["mantissa"], t["bias"]
  offset = b - 128 * q.sum(1, dtype=np.int64)
  assert np.abs(offset).max() < 2**31 and e.min() >= 0 and e.max() < 32
  words = np.stack([(e.astype(np.int64) << 10 | m.astype(np.int64)), offset.astype(np.int64)])
  words = words.reshape(2, -1, 32).transpose(1, 0, 2).astype(np.int32)
  w = weight_tiles(q)
  tiles = w.shape[1]
  if tiles % 2: w = np.pad(w, ((0, 0), (0, 1), (0, 0)))
  segments = -(-tiles // 64)
  if segments == 1:
    per = 64 // w.shape[1]
    return [(w[i:i + per], words[i:i + per]) for i in range(0, len(w), per)]
  return [(w[i, 64 * s:64 * s + 64], *([words[i]] if s == 0 else [])) for i in range(len(w)) for s in range(segments)]

def pack_big_depthwise(t:dict[str, np.ndarray]) -> bytes:
  q = np.pad(t["weight"], ((0, 0), (0, 0), (1, 0))).reshape(-1, 32, 28, 2).transpose(0, 2, 1, 3).astype(np.int16)
  return np.concatenate([q.reshape(len(q), -1).view(np.int32), t["bias"].reshape(-1, 32).astype(np.int64).astype(np.int32),
                         t["shift"].reshape(-1, 32).astype(np.int32)], 1).tobytes()
