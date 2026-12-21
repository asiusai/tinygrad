"""Compile an openpilot NPU model (big.safetensors or monitoring.safetensors) for the Hexagon DSP into a TinyJit artifact, as compile_onnx.py does
for ONNX models. Run it on the device: it captures the jits on the DSP.

The artifact has 'run' (called as run(output_buffers, **inputs)), 'input_specs', 'output_specs' and 'metadata' with the output slices.
The big model also has 'reset' (a new drive) and 'prepare_next' (keys and values of old frames, between frames)."""
import argparse, base64, pickle
import numpy as np
from tinygrad import Tensor, Device, TinyJit, Context
from extra.hexagon.models import BigDriving, DriverMonitoring, KModel
from examples.openpilot.helpers import dump_pickle, load_pickle

# flat input and output buffers, as the DSP programs read them
SPECS = {
  "big": ({"pixels": ((2 * 6 * 128 * 256,), "uint8"), "controls": ((12,), "float32")}, {"outputs": ((2066,), "float32")}),
  "kmodel": ({"pixels": ((2 * 6 * 128 * 256,), "uint8"), "controls": ((12,), "float32"),
              "nav_map": ((256 * 256,), "float32"), "navigation": ((47,), "float32")}, {"outputs": ((2196,), "float32")}),
  "monitoring": ({"cam": ((5444,), "uint8"), "pixels": ((760 * 1408,), "uint8")}, {"outputs": ((553,), "float32")}),
}

def buffers(specs:dict, device:str) -> dict[str, Tensor]:
  return {k: Tensor(np.zeros(shape, dtype), device=device).realize() for k, (shape, dtype) in specs.items()}

def compile_dsp(kind:str, weights:str, output:str) -> None:
  device = Device.DEFAULT
  model = BigDriving(weights, device) if kind == "big" else KModel(weights, device) if kind == "kmodel" else DriverMonitoring(weights, device)
  input_shapes, output_shapes = SPECS[kind]
  out_size = max(v[1] for v in model.meta["output_slices"].values())
  output_shapes = {"outputs": ((out_size,), "float32")}

  @TinyJit
  def run(output_buffers, **inputs):
    output_buffers["outputs"].assign(model._forward(*inputs.values())).realize()

  jits = {"run": run}
  if kind in ("big", "kmodel"):
    jits["reset"] = TinyJit(lambda: model._reset_fn().realize())
  if kind == "big":
    jits["prepare_next"] = TinyJit(lambda: model._prepare_next_fn().realize())

  inputs, outputs = buffers(input_shapes, device), buffers(output_shapes, device)
  def frame(seed:int) -> None:
    r = np.random.default_rng(seed)
    values = {k: r.integers(0, 256, shape).astype(np.uint8) for k, (shape, dtype) in input_shapes.items() if dtype == "uint8"}
    if kind in ("big", "kmodel"): values["controls"] = (r.standard_normal(12) * 0.1).astype(np.float32)
    if kind == "kmodel":
      values["nav_map"] = (r.integers(0, 2, 256 * 256) * 255.0).astype(np.float32) if seed == 1 else np.zeros(256 * 256, np.float32)
      values["navigation"] = (r.standard_normal(47) * 0.1).astype(np.float32)
    if kind == "monitoring":  # camera table: every output pixel reads row 0, column 0..127 of a 1408 byte stride, and a calibration
      values["cam"] = np.zeros(5444, np.uint8)
      values["cam"][5428:5432] = np.frombuffer(np.int32(1408).tobytes(), np.uint8)
      values["cam"][5432:5444] = np.frombuffer((r.standard_normal(3) * 0.1).astype(np.float32).tobytes(), np.uint8)
    for k, v in values.items(): inputs[k].assign(Tensor(v, device=device)).realize()
  def sequence(js:dict) -> list[np.ndarray]:
    """outputs of 3 frames after a reset, with the same inputs every time"""
    if "reset" in js: js["reset"]()
    ys = []
    for i in range(3):
      frame(i)
      js["run"](output_buffers=outputs, **inputs)
      ys.append(outputs["outputs"].numpy().copy())
      if "prepare_next" in js: js["prepare_next"]()
    return ys

  for _ in range(3): sequence(jits)  # run, capture, run captured
  expected = sequence(jits)
  assert any(not np.array_equal(expected[0], y) for y in expected[1:]), "outputs do not change with the inputs"

  specs = {k: (shape, dtype, device) for k, (shape, dtype) in input_shapes.items()}
  out_specs = {k: (shape, dtype, device) for k, (shape, dtype) in output_shapes.items()}
  slices = {k: slice(*v) for k, v in model.meta["output_slices"].items()}
  extra_meta = {k: str(v) for k, v in model.meta.items() if k not in ("format", "kind", "output_slices")}
  metadata = {"metadata": {"output_slices": base64.b64encode(pickle.dumps(slices)).decode(), **extra_meta},
              "input_shapes": {k: v[0] for k, v in input_shapes.items()},
              "output_shapes": {k: v[0] for k, v in output_shapes.items()}}
  dump_pickle({"metadata": metadata, **jits, "input_specs": specs, "output_specs": out_specs}, output)

  # the pickled jits give the same outputs
  loaded = load_pickle(output, out_of_band=True)
  got = sequence({k: loaded[k] for k in jits})
  for e, g in zip(expected, got): np.testing.assert_array_equal(e, g)
  print(f"compiled {kind} -> {output}")

if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("kind", choices=SPECS)
  parser.add_argument("weights", help="big.safetensors or monitoring.safetensors")
  parser.add_argument("output", help="output .pkl")
  args = parser.parse_args()
  with Context(DEV="DSP"): compile_dsp(args.kind, args.weights, args.output)
