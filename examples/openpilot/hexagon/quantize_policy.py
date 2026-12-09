#!/usr/bin/env python3
"""8-bit weights for the policy of the driving model: quantize_policy.py MODEL.onnx CALIBRATION.npz DRIVES...
compile_npu.EIGHT_BIT selects the matrices. GPTQ chooses the rounding of each weight from the covariance of the inputs of its matrix on recorded
drives, and each row takes the scale with the smallest error. The tool adds the weights and their scales to the calibration file, and prints
the error of all outputs on the test drives against the original weights.

DRIVES: .npy files of consecutive frames, (n, 2, 6, 128, 256) planes as modeld makes them. Every seventh file is for the test.
Needs onnx and onnxruntime.
"""
import argparse
import base64
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
sys.path.insert(0, str(Path(__file__).parent))
import compile_npu as npu

SCALES = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7)       # of the largest weight of a row: a smaller one cuts it off, but rounds the others better


def float32(model):
  """The model with single-precision weights, as on the DSP"""
  for i in model.graph.initializer:
    if i.data_type == onnx.TensorProto.FLOAT16:
      i.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(i).astype(np.float32), i.name))
  for n in model.graph.node:
    for a in n.attribute:
      if n.op_type == 'Cast' and a.name == 'to' and a.i == onnx.TensorProto.FLOAT16:
        a.i = onnx.TensorProto.FLOAT
      if a.type == onnx.AttributeProto.TENSOR and a.t.data_type == onnx.TensorProto.FLOAT16:
        a.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(a.t).astype(np.float32), a.t.name))
  for v in [*model.graph.value_info, *model.graph.input, *model.graph.output]:
    if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT16:
      v.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
  return model


def matrices(model, select):
  """{name of compile_npu.py: (node, initializer, True if the initializer is transposed)} of the selected matrix products"""
  inverse = {v: k for k, v in npu.RENAMED.items()}
  inits, found = {i.name for i in model.graph.initializer}, {}
  for n in model.graph.node:
    if n.op_type in ('MatMul', 'Gemm') and n.input[1] in inits:
      name = inverse.get(n.input[1], n.input[1].removeprefix('model.').removesuffix('.weight'))
      transposed = n.op_type == 'MatMul' or not any(a.name == 'transB' and a.i for a in n.attribute)
      if re.match(select, name):
        found[name] = (n, n.input[1], transposed)
  return found


def session(model, extra=()):
  for name in extra:
    model.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
  options = ort.SessionOptions()
  options.log_severity_level = 3
  return ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider'])


def drive(s, planes, seen=lambda outputs: None):
  """Run the model over consecutive frames: the outputs of each frame"""
  shapes, names = {i.name: i.shape for i in s.get_inputs()}, [o.name for o in s.get_outputs()]
  state = {k: np.zeros(v, np.uint8 if k == 'state_img_q' else np.float32) for k, v in shapes.items() if k.startswith('state_')}
  found = []
  for p in planes:
    r = dict(zip(names, s.run(None, {'new_img': p, 'desire': np.zeros(8, np.float32), 'traffic_convention': np.array([[1, 0]], np.float32),
                                      'action_t': np.array([[.3, .5]], np.float32), **state}), strict=True))
    state = {k.removeprefix('next_'): v for k, v in r.items() if k.startswith('next_')}
    seen(r)
    found.append(r['outputs'][0])
  return np.array(found, np.float64)


def gptq(W, H, step, block=128, damp=.01):
  """W (outputs, inputs), H (inputs, inputs), step per row. Columns in the order of the diagonal of H."""
  W, H = W.astype(np.float64).copy(), H.copy()
  dead = np.diag(H) == 0
  H[dead, dead], W[:, dead] = 1, 0
  order = np.argsort(-np.diag(H))
  W, H = W[:, order], H[order][:, order]
  H += damp * np.mean(np.diag(H)) * np.eye(len(H))
  U = np.linalg.cholesky(np.linalg.inv(H)).T
  Q = np.zeros_like(W)
  for i1 in range(0, W.shape[1], block):
    i2 = min(i1 + block, W.shape[1])
    E = np.zeros((len(W), i2 - i1))
    for i in range(i1, i2):
      Q[:, i] = np.clip(np.round(W[:, i] / step), -127, 127)
      E[:, i - i1] = (W[:, i] - Q[:, i] * step) / U[i, i]
      W[:, i:i2] -= np.outer(E[:, i - i1], U[i, i:i2])
    W[:, i2:] -= E @ U[i1:i2, i2:]
  return Q[:, np.argsort(order)]


def rounded(W, H):
  """8-bit weights and the step of each row, with the smallest error for the inputs"""
  best, steps, errors = None, None, None
  for scale in SCALES:
    step = np.maximum(np.abs(W).max(1), 1e-12) * scale / 127
    Q = gptq(W, H, step)
    D = W - Q * step[:, None]
    e = np.einsum('ij,jk,ik->i', D, H, D)
    better = np.ones(len(W), bool) if errors is None else e < errors
    best = Q if best is None else np.where(better[:, None], Q, best)
    steps = step if steps is None else np.where(better, step, steps)
    errors = e if errors is None else np.minimum(e, errors)
  return best.astype(np.int8), steps.astype(np.float32)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('onnx', type=Path)
  parser.add_argument('calibration', type=Path)
  parser.add_argument('drives', nargs='+', type=Path)
  parser.add_argument('--select', default=npu.EIGHT_BIT, help='regular expression for the names of the matrices')
  args = parser.parse_args()
  calibration_drives, test_drives = [p for i, p in enumerate(args.drives) if i % 7], args.drives[::7]
  base = float32(onnx.load(args.onnx))
  inits = {i.name: i for i in base.graph.initializer}
  chosen = matrices(base, args.select)
  inputs = sorted({n.input[0] for n, _, _ in chosen.values()})
  copy = onnx.ModelProto()
  copy.CopyFrom(base)
  cache = args.calibration.with_name(args.calibration.stem + '-covariances.npz')
  H = {}
  if cache.is_file():
    with np.load(cache) as data:
      H = dict(data)
  missing = [k for k in inputs if k not in H]
  if missing:
    s, found = session(copy, missing), {k: 0. for k in missing}

    def accumulate(r):
      for k in missing:
        x = r[k].reshape(-1, r[k].shape[-1]).astype(np.float64)
        found[k] = found[k] + x.T @ x
    for path in calibration_drives:
      drive(s, np.load(path), accumulate)
    H.update(found)
    np.savez(cache, **H)
  print(f'{len(chosen)} matrices, covariances from {len(calibration_drives)} drives', flush=True)

  with np.load(args.calibration) as data:
    calibration = {k: v for k, v in data.items() if not k.startswith(('q8.', 'step8.'))}
  for name, (node, init, transposed) in chosen.items():
    w = numpy_helper.to_array(inits[init]).astype(np.float64)
    W = w.T if transposed else w
    q, step = rounded(W, H[node.input[0]])
    calibration[f'q8.{name}'], calibration[f'step8.{name}'] = q, step
    value = (q * step[:, None].astype(np.float64)).astype(np.float32)
    inits[init].CopyFrom(numpy_helper.from_array(value.T if transposed else value, init))
  np.savez_compressed(args.calibration, **calibration)

  original, rounded_model = session(float32(onnx.load(args.onnx))), session(base)
  full = np.concatenate([drive(original, np.load(p))[4:] for p in test_drives])
  have = np.concatenate([drive(rounded_model, np.load(p))[4:] for p in test_drives])
  e, lateral = have - full, pickle.loads(base64.b64decode(npu.read_onnx(args.onnx)[3]['output_slices']))['action'].start
  weights = sum(numpy_helper.to_array(inits[i]).size for _, i, _ in chosen.values())
  print(f'{args.calibration}: {weights / 1e6:.2f} M weights with 8 bits. {len(test_drives)} test drives: error of all outputs '
        f'{100 * np.linalg.norm(e) / np.linalg.norm(full):.3f} %, lateral acceleration largest {np.abs(e[:, lateral]).max():.4f} m/s^2')


if __name__ == '__main__':
  main()
