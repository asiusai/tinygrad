"""Compile an openpilot NPU model (big.safetensors or monitoring.safetensors) for the Hexagon DSP into a TinyJit safetensors artifact,
as compile_onnx.py does for ONNX models. Run it on the device: it captures the jits on the DSP.

The artifact has 'run' (called as run(output_buffers, **inputs)), 'input_specs', 'output_specs' and 'metadata' with the output slices.
The big model also has 'reset' (a new drive) and 'prepare_next' (keys and values of old frames, between frames)."""
import argparse, base64, pickle, time
import numpy as np
from tinygrad import Tensor, Device, TinyJit, Context
from extra.hexagon.models import BigDriving, DriverMonitoring
from examples.openpilot.helpers import allocate_inputs, save_artifact, load_artifact, make_retargetable, retarget

# flat input and output buffers, as the DSP programs read them
SPECS = {
  "big": ({"pixels": ((2 * 6 * 128 * 256,), "uint8"), "controls": ((12,), "float32")}, {"outputs": ((2066,), "float32")}),
  "monitoring": ({"cam": ((5444,), "uint8"), "pixels": ((760 * 1408,), "uint8")}, {"outputs": ((553,), "float32")}),
}

def _frame_values(kind:str, input_specs:dict, seed:int) -> dict[str, np.ndarray]:
  r = np.random.default_rng(seed)
  values = {k: r.integers(0, 256, shape).astype(np.uint8) for k, (shape, dtype, _) in input_specs.items() if dtype == "uint8"}
  if kind == "big": values["controls"] = (r.standard_normal(12) * 0.1).astype(np.float32)
  else:  # camera table: every output pixel reads row 0, column 0..127 of a 1408 byte stride, and a calibration
    values["cam"] = np.zeros(5444, np.uint8)
    values["cam"][5428:5432] = np.frombuffer(np.int32(1408).tobytes(), np.uint8)
    values["cam"][5432:5444] = np.frombuffer((r.standard_normal(3) * 0.1).astype(np.float32).tobytes(), np.uint8)
  return values

def compile_dsp(kind:str, weights:str, output:str, benchmark_runs:int=20, retargetable:bool=False) -> None:
  device = Device.DEFAULT
  model = BigDriving(weights, device) if kind == "big" else DriverMonitoring(weights, device)
  input_shapes, output_shapes = SPECS[kind]
  out_size = max(v[1] for v in model.meta["output_slices"].values())
  output_shapes = {"outputs": ((out_size,), "float32")}
  specs = {k: (shape, dtype, device) for k, (shape, dtype) in input_shapes.items()}
  out_specs = {k: (shape, dtype, device) for k, (shape, dtype) in output_shapes.items()}

  @TinyJit
  def run(output_buffers, **inputs):
    output_buffers["outputs"].assign(model._forward(*inputs.values())).realize()

  jits = {"run": run}
  if kind == "big":
    jits["reset"] = TinyJit(lambda: model._reset_fn().realize())
    jits["prepare_next"] = TinyJit(lambda: model._prepare_next_fn().realize())

  inputs, outputs = allocate_inputs(specs), allocate_inputs(out_specs)
  def sequence(js:dict, in_specs:dict, in_bufs:dict, out_bufs:dict) -> list[np.ndarray]:
    """outputs of 3 frames after a reset, with the same inputs every time"""
    if "reset" in js: js["reset"]()
    ys = []
    for i in range(3):
      for k, v in _frame_values(kind, in_specs, i).items(): in_bufs[k].assign(Tensor(v, device=device)).realize()
      js["run"](output_buffers=out_bufs, **in_bufs)
      ys.append(out_bufs["outputs"].numpy().copy())
      if "prepare_next" in js: js["prepare_next"]()
    return ys

  for _ in range(3): sequence(jits, specs, inputs, outputs)  # run, capture, run captured
  expected = sequence(jits, specs, inputs, outputs)
  assert any(not np.array_equal(expected[0], y) for y in expected[1:]), "outputs do not change with the inputs"

  # benchmarks
  for i in range(benchmark_runs):
    Device.default.synchronize()
    st = time.perf_counter()
    run(output_buffers=outputs, **inputs)
    Device.default.synchronize()
    print(f"  [{i}/{benchmark_runs}] {(time.perf_counter()-st)*1e3:.2f} ms")
    if "prepare_next" in jits: jits["prepare_next"]()
  if "reset" in jits: jits["reset"]()

  if retargetable:
    for j in jits.values(): make_retargetable(j)

  slices = {k: slice(*v) for k, v in model.meta["output_slices"].items()}
  metadata = {"metadata": {"output_slices": base64.b64encode(pickle.dumps(slices)).decode()}, "input_shapes": {k: v[0] for k, v in input_shapes.items()},
              "output_shapes": {k: v[0] for k, v in output_shapes.items()}}
  save_artifact(output, run if len(jits) == 1 else jits, metadata=metadata, input_specs=specs, output_specs=out_specs)

  # test saved jit
  loaded = load_artifact(output)
  if retargetable:
    for k in jits: retarget(loaded[k])
  loaded_inputs, loaded_outputs = allocate_inputs(loaded["input_specs"]), allocate_inputs(loaded["output_specs"])
  got = sequence({k: loaded[k] for k in jits}, loaded["input_specs"], loaded_inputs, loaded_outputs)
  for e, g in zip(expected, got): np.testing.assert_array_equal(e, g)
  print(f"compiled {kind} -> {output}")

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("kind", choices=SPECS)
  parser.add_argument("weights", help="big.safetensors or monitoring.safetensors")
  parser.add_argument("output", help="output .safetensors")
  parser.add_argument("--benchmark-runs", type=int, default=20)
  parser.add_argument("--retargetable", action="store_true", help="output retargetable jit (requires recompilation of host kernels when loading)")
  args = parser.parse_args()
  with Context(DEV="DSP"): compile_dsp(args.kind, args.weights, args.output, args.benchmark_runs, args.retargetable)
