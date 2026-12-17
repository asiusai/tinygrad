# Offline compiler/exporter and fast zero-compile loader for Hexagon v68 DSP models (.pkl + out-of-band weights).
# Build-time (scons / PC): python3 -m extra.hexagon.export <big|monitoring> <weights.safetensors> <out.pkl>
# Runtime (Dragon):        model = load_dsp_model("path/to/big_tinygrad.pkl")
from __future__ import annotations
import argparse, hashlib, math, os, pickle, struct, time
from pathlib import Path
import numpy as np
from tinygrad import Tensor, Device, Context, dtypes
from tinygrad.device import Buffer
from tinygrad.dtype import DType, _to_np_dtype
from tinygrad.uop.ops import UOp
from tinygrad.codegen import create_linear
from tinygrad.engine.jit import bind_export, jit_lower
from tinygrad.engine.realize import run_linear
from tinygrad.runtime.ops_dsp import DSPCompiler, DSPDevice
from tinygrad.runtime.support.dsp_runtime import DSP_RUNTIME_C
from extra.hexagon.layout import chunk_size
from extra.hexagon.big_ops import BIG_STATE_BYTES
from extra.hexagon.models.big_driving import BigDriving
from extra.hexagon.models.monitoring import DriverMonitoring

FORMAT_VERSION = 1
BLOB_ALIGN = 256
_DTYPE_BY_NAME: dict[str, DType] = {"uint8": dtypes.uint8, "uint32": dtypes.uint32, "int32": dtypes.int32, "float32": dtypes.float}

def _dtype_name(dt:DType) -> str:
  for name, val in _DTYPE_BY_NAME.items():
    if val == dt: return name
  raise ValueError(f"unsupported export dtype: {dt}")

def _stream_write_parts(f, data:list | np.ndarray) -> int:
  written = 0
  items = data if isinstance(data, list) else [data]
  for p in items:
    mv = memoryview(p).cast("B") if isinstance(p, (bytes, bytearray, memoryview)) else memoryview(np.ascontiguousarray(p)).cast("B")
    f.write(mv)
    written += len(mv)
  return written

def export_dsp_model(kind:str, weights_path:str, out_path:str, host_arch:str="arm64,generic") -> None:
  """Compile a Hexagon DSP model offline (ALLOW_DEVICE_USAGE=0) into a .pkl with out-of-band 256B-aligned weights."""
  t0 = time.perf_counter()
  dev_ctx = f"DSP::v68;CPU:CLANG:{host_arch}"
  with Context(DEV=dev_ctx, HCQ_RUNTIME_DEV=f"CPU:CLANG:{host_arch}", ALLOW_DEVICE_USAGE=0):
    if kind == "big":
      model = BigDriving(weights_path, device="DSP", export=True)
      input_specs = {"pixels": ((2, 6, 128, 256), "uint8"), "controls": ((12,), "float32")}
      output_spec = ((2066,), "float32")
      state_bytes = BIG_STATE_BYTES
      pixels_t = Tensor(UOp.new_buffer("DSP", 2 * 6 * 128 * 256, dtypes.uint8))
      controls_t = Tensor(UOp.new_buffer("DSP", 12, dtypes.float))
      output_t = Tensor(UOp.new_buffer("DSP", 2066, dtypes.float))
      io_tensors = {"pixels": pixels_t, "controls": controls_t, "output": output_t}
    elif kind == "monitoring":
      model = DriverMonitoring(weights_path, device="DSP", export=True)
      input_specs = {"cam": ((5444,), "uint8"), "pixels": ((760, 1408), "uint8")}
      output_spec = ((553,), "float32")
      state_bytes = 0
      cam_t = Tensor(UOp.new_buffer("DSP", 5444, dtypes.uint8))
      pixels_t = Tensor(UOp.new_buffer("DSP", 760 * 1408, dtypes.uint8))
      output_t = Tensor(UOp.new_buffer("DSP", 553, dtypes.float))
      io_tensors = {"cam": cam_t, "pixels": pixels_t, "output": output_t}
    else:
      raise ValueError(f"unknown DSP model kind: {kind!r} (expected 'big' or 'monitoring')")

    # Capture Ops.BUFFER identities BEFORE assign() mutates output_t.uop to Ops.AFTER
    all_tensors = {**model._named_tensors, **io_tensors}
    buf_to_name = {t.uop.base: name for name, t in all_tensors.items()}
    held_set = set(buf_to_name.keys())

    if kind == "big":
      exprs = {
        "reset": model._reset_fn(),
        "step": output_t.assign(model._forward(pixels_t, controls_t)),
        "prepare_next": model._prepare_next_fn(),
      }
    else:
      exprs = {"step": output_t.assign(model._forward(cam_t, pixels_t))}

    graphs: dict[str, tuple[UOp, list[str]]] = {}
    for gname, expr in exprs.items():
      fn, externs = Tensor.export(expr)
      with Context(NO_MEMORY_PLANNER=1): lin = bind_export(create_linear(fn), externs)
      linear, held = jit_lower(lin, held_set, [])
      missing = [e for e in held if e not in buf_to_name]
      if missing: raise RuntimeError(f"export {kind}.{gname} has unbound externs: {missing}")
      names = [buf_to_name[e] for e in held]
      if gname == "step": assert "output" in names, f"export {kind}.step missing output extern"
      graphs[gname] = (linear, names)

  # Precompile resident dsp_runtime.so so cold runtime load never invokes clang
  rt_hash = hashlib.sha256(DSP_RUNTIME_C.encode()).hexdigest()
  rt_so = DSPCompiler(arch="v68").compile_runtime(DSP_RUNTIME_C)

  # Compute 256-byte-aligned out-of-band blob layout (no 408 MB RAM copy)
  weight_layout: list[tuple[str, int, int, str]] = []
  offset = 0
  for name, (data, dt) in model._weight_data.items():
    offset += (-offset) % BLOB_ALIGN
    nbytes = chunk_size(tuple(data)) if isinstance(data, list) else int(data.nbytes)
    weight_layout.append((name, nbytes, offset, _dtype_name(dt)))
    offset += nbytes
  blob_bytes = offset + (-offset) % BLOB_ALIGN

  header = {
    "version": FORMAT_VERSION,
    "kind": kind,
    "host_arch": host_arch,
    "output_slices": {k: (v.start, v.stop) for k, v in model.output_slices.items()},
    "inputs": input_specs,
    "output": output_spec,
    "state_bytes": state_bytes,
    "weights": weight_layout,
    "blob_bytes": blob_bytes,
    "runtime": (rt_hash, rt_so),
    "graphs": graphs,
  }
  header_bytes = pickle.dumps(header, protocol=pickle.HIGHEST_PROTOCOL)

  out = Path(out_path)
  out.parent.mkdir(parents=True, exist_ok=True)
  tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")
  try:
    with open(tmp, "wb") as f:
      f.write(struct.pack("<Q", len(header_bytes)))
      f.write(header_bytes)
      pos = 0
      for name, nbytes, target_off, _ in weight_layout:
        if target_off > pos:
          f.write(bytes(target_off - pos))
          pos = target_off
        w = _stream_write_parts(f, model._weight_data[name][0])
        assert w == nbytes, f"{name}: wrote {w} != expected {nbytes}"
        pos += w
      if blob_bytes > pos: f.write(bytes(blob_bytes - pos))
    os.replace(tmp, out)
  except BaseException:
    if tmp.exists(): tmp.unlink()
    raise
  print(f"exported {kind} -> {out} ({out.stat().st_size / 1e6:.2f} MB, header {len(header_bytes) / 1e3:.1f} KB) in {time.perf_counter() - t0:.2f}s")


class CompiledDSPModel:
  """Pre-compiled Hexagon v68 DSP model loaded from a .pkl artifact (zero runtime graph build or clang compile)."""
  def __init__(self, pkl_path:str, device:str="DSP"):
    with open(pkl_path, "rb") as f:
      hdr_len, = struct.unpack("<Q", f.read(8))
      hdr = pickle.loads(f.read(hdr_len))
      if hdr.get("version") != FORMAT_VERSION:
        raise ValueError(f"unsupported DSP .pkl version: {hdr.get('version')}")

      # Provide precompiled dsp_runtime.so before opening Device["DSP"] (avoids cold clang compile)
      if "runtime" in hdr and DSPDevice._precompiled_runtime is None:
        DSPDevice._precompiled_runtime = hdr["runtime"]

      self._dev = Device[device]
      self.kind: str = hdr["kind"]
      self.output_slices: dict[str, slice] = {k: slice(*v) for k, v in hdr["output_slices"].items()}

      # Stream entire packed weight blob directly from disk into one DSP DMA-BUF mmap
      blob_bytes = int(hdr["blob_bytes"])
      self._blob = Buffer(device, blob_bytes).ensure_allocated()
      blob_host = self._blob._storage.host
      assert blob_host is not None, "DSP blob buffer must be host-mapped"
      mv = blob_host.mv[:blob_bytes]
      got = 0
      while got < blob_bytes:
        n = f.readinto(mv[got:])
        if not n: raise EOFError(f"truncated DSP weight blob in {pkl_path}: read {got}/{blob_bytes}")
        got += n

    # Zero-copy Buffer views into the single weight DMA-BUF
    self._bufs: list[Buffer] = [self._blob]
    uops: dict[str, UOp] = {}
    for name, nbytes, offset, dt_name in hdr["weights"]:
      dt = _DTYPE_BY_NAME[dt_name]
      vbuf = self._blob.view(nbytes, offset).ensure_allocated()
      self._bufs.append(vbuf)
      uops[name] = UOp.from_buffer(vbuf, dt)

    if hdr["state_bytes"] > 0:
      sbuf = Buffer(device, int(hdr["state_bytes"])).ensure_allocated()
      self._bufs.append(sbuf)
      uops["state"] = UOp.from_buffer(sbuf, dtypes.uint8)

    # Zero-copy host-mapped input and output numpy views
    self.inputs: dict[str, np.ndarray] = {}
    for name, (shape, dt_name) in hdr["inputs"].items():
      dt = _DTYPE_BY_NAME[dt_name]
      buf = Buffer(device, math.prod(shape) * dt.itemsize).ensure_allocated()
      self._bufs.append(buf)
      uops[name] = UOp.from_buffer(buf, dt)
      host = buf._storage.host
      assert host is not None
      arr = np.frombuffer(host.mv, _to_np_dtype(dt), math.prod(shape)).reshape(shape)
      arr.fill(0)
      self.inputs[name] = arr

    out_shape, out_dt_name = hdr["output"]
    out_dt = _DTYPE_BY_NAME[out_dt_name]
    out_buf = Buffer(device, math.prod(out_shape) * out_dt.itemsize).ensure_allocated()
    self._bufs.append(out_buf)
    uops["output"] = UOp.from_buffer(out_buf, out_dt)
    out_host = out_buf._storage.host
    assert out_host is not None
    self.output: np.ndarray = np.frombuffer(out_host.mv, _to_np_dtype(out_dt), math.prod(out_shape)).reshape(out_shape)

    # Link precompiled Hexagon .so kernels and patch all command-buffer addresses once
    self._linked: dict[str, UOp] = {}
    self._externs: dict[str, tuple[UOp, ...]] = {}
    for gname, (linear, extern_names) in hdr["graphs"].items():
      ext = tuple(uops[n] for n in extern_names)
      self._externs[gname] = ext
      self._linked[gname] = Tensor.link(linear, ext)

    if "reset" in self._linked: self.reset()

  def _exec(self, gname:str) -> None:
    run_linear(self._linked[gname], dict(self._dev.var_vals), input_uops=self._externs[gname], update_stats=False, jit=True)
    self._dev.synchronize()

  def reset(self) -> None: self._exec("reset")
  def prepare_next(self) -> None: self._exec("prepare_next")
  def run(self) -> np.ndarray:
    self._exec("step")
    return self.output


def load_dsp_model(pkl_path:str, device:str="DSP") -> CompiledDSPModel:
  return CompiledDSPModel(pkl_path, device=device)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Compile a Hexagon v68 DSP model offline into a .pkl artifact.")
  parser.add_argument("kind", choices=("big", "monitoring"))
  parser.add_argument("weights", help="Input .safetensors weights path")
  parser.add_argument("output", help="Output .pkl path")
  parser.add_argument("--host-arch", default="arm64,generic", help="CPU submitter target arch (default: arm64,generic)")
  args = parser.parse_args()
  export_dsp_model(args.kind, args.weights, args.output, host_arch=args.host_arch)
