#!/usr/bin/env python3
"""8-bit weights for the policy of the driving model: quantize_policy.py MODEL.onnx CALIBRATION.npz DRIVES... --test DRIVES...
compile_npu.EIGHT_BIT selects the matrices. GPTQ chooses the rounding of each weight from the covariance of the inputs of its matrix on recorded
drives, each row takes the scale with the smallest error, and the bias takes the mean error. The tool adds the weights, their scales and the
bias corrections to the calibration file, and prints the error of all outputs on the test drives against the original weights.

DRIVES: the drive files of export_images.py. Needs onnx and onnxruntime.
"""
import argparse
import base64
import multiprocessing
import os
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
WARM = 36                                             # frames until the policy has its full history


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


def matrices(model, select=npu.EIGHT_BIT):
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


# ***** the model on recorded drives, one process per drive *****

SESSIONS: list = []


def start(models, extra):
  """In each worker: a session for each model. extra: tensors of the first model to return too"""
  options = ort.SessionOptions()
  options.log_severity_level, options.intra_op_num_threads, options.inter_op_num_threads = 3, 2, 1
  options.add_session_config_entry('session.intra_op.allow_spinning', '0')
  for i, data in enumerate(models):
    model = onnx.load_from_string(data)
    for name in extra if i == 0 else ():
      model.graph.output.append(helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    SESSIONS.append(ort.InferenceSession(model.SerializeToString(), options, providers=['CPUExecutionProvider']))
  SESSIONS.append(extra)


def drive(s, path, seen=lambda outputs: None):
  """Run the model over the consecutive frames of a file, with its other inputs: the outputs of each frame after the first ones"""
  with np.load(path) as data:
    planes, desire, traffic, delays = (data[k] for k in ('planes', 'desire', 'traffic_convention', 'action_t'))
  shapes, names = {i.name: i.shape for i in s.get_inputs()}, [o.name for o in s.get_outputs()]
  state = {k: np.zeros(v, np.uint8 if k == 'state_img_q' else np.float32) for k, v in shapes.items() if k.startswith('state_')}
  found = []
  for i, p in enumerate(planes):
    r = dict(zip(names, s.run(None, {'new_img': p, 'desire': desire[i], 'traffic_convention': traffic[None], 'action_t': delays[None], **state}), strict=True))
    state = {k.removeprefix('next_'): v for k, v in r.items() if k.startswith('next_')}
    if i >= WARM:
      seen(r)
      found.append(r['outputs'][0])
  return np.array(found, np.float64)


def moments(path):
  """Of each matrix input of one drive: the sum of x x', the sum of x, and the number of rows"""
  rows: dict[str, list] = {k: [] for k in SESSIONS[-1]}
  drive(SESSIONS[0], path, lambda r: [v.append(r[k].reshape(-1, r[k].shape[-1])) for k, v in rows.items()])
  found = {}
  for k, v in rows.items():
    x = np.concatenate(v).astype(np.float64)
    found[k] = [x.T @ x, x.sum(0), len(x)]
  return found


def outputs(path):
  """The outputs of each model on one drive"""
  return [drive(s, path) for s in SESSIONS[:-1]]


def run(function, models, paths, extra=()):
  """The results of a function for each drive, in order. One process per two CPUs.
  Their matrix library gets one thread: with its own threads in each process, the PC only switches between them."""
  names = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
  before = {k: os.environ.get(k) for k in names}
  os.environ.update(dict.fromkeys(names, '1'))
  try:
    with multiprocessing.get_context('spawn').Pool(max(1, (multiprocessing.cpu_count() - 2) // 2), start, ([m.SerializeToString() for m in models], extra)) as pool:
      yield from pool.imap(function, paths, 1)
  finally:
    for k, v in before.items():
      os.environ.pop(k) if v is None else os.environ.update({k: v})


# ***** rounding *****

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
  """8-bit weights and the step of each row, with the smallest error for inputs with the covariance H"""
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


def quantize(base, chosen, statistics):
  """Round the chosen matrices of the model in place. Returns the entries for the calibration file."""
  inits, found = {i.name: i for i in base.graph.initializer}, {}
  for name, (node, init, transposed) in chosen.items():
    w = numpy_helper.to_array(inits[init]).astype(np.float64)
    W = w.T if transposed else w
    total, first, count = statistics[node.input[0]]
    mean = first / count
    q, step = rounded(W, total / count - np.outer(mean, mean))
    value = q * step[:, None].astype(np.float64)
    found[f'q8.{name}'], found[f'step8.{name}'], found[f'bias8.{name}'] = q, step, ((W - value) @ mean).astype(np.float32)
    inits[init].CopyFrom(numpy_helper.from_array((value.T if transposed else value).astype(np.float32), init))
    correct(base, node, found[f'bias8.{name}'])
  return found


def correct(model, node, shift):
  """Add the mean error of a rounded matrix behind its product"""
  inits = {i.name: i for i in model.graph.initializer}
  if node.op_type == 'Gemm' and len(node.input) > 2:
    b = inits[node.input[2]]
    b.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(b).astype(np.float32) + shift, b.name))
    return
  out, raw, name = node.output[0], node.output[0] + '.rounded', node.output[0] + '.shift'
  node.output[0] = raw
  model.graph.initializer.append(numpy_helper.from_array(shift, name))
  model.graph.node.insert(list(model.graph.node).index(node) + 1, helper.make_node('Add', [raw, name], [out]))


def report(title, full, have, lateral):
  e = have - full
  print(f'{title}: error of all outputs {100 * np.linalg.norm(e) / np.linalg.norm(full):.3f} %, lateral acceleration largest {np.abs(e[:, lateral]).max():.4f} '
        f'rms {e[:, lateral].std():.4f} m/s^2', flush=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('onnx', type=Path)
  parser.add_argument('calibration', type=Path)
  parser.add_argument('drives', nargs='+', type=Path)
  parser.add_argument('--test', nargs='+', type=Path, required=True, help='drives that the calibration did not see')
  args = parser.parse_args()
  base = float32(onnx.load(args.onnx))
  chosen = matrices(base)
  inputs = sorted({n.input[0] for n, _, _ in chosen.values()})
  cache, statistics = args.calibration.with_name(args.calibration.stem + '-moments.pkl'), {}
  if cache.is_file():
    statistics = pickle.loads(cache.read_bytes())
  if missing := [k for k in inputs if k not in statistics]:
    for found in run(moments, [base], args.drives, missing):
      for k, f in found.items():
        statistics[k] = [a + b for a, b in zip(statistics.get(k, (0., 0., 0)), f, strict=True)]
    cache.write_bytes(pickle.dumps(statistics))
  print(f'{len(chosen)} matrices, statistics of {len(args.drives)} drives', flush=True)

  with np.load(args.calibration) as data:
    calibration = {k: v for k, v in data.items() if not k.startswith(('q8.', 'step8.', 'bias8.'))}
  original = float32(onnx.load(args.onnx))
  calibration |= quantize(base, chosen, statistics)
  np.savez_compressed(args.calibration, **calibration)

  full, have = (np.concatenate(x) for x in zip(*run(outputs, [original, base], args.test), strict=True))
  lateral = pickle.loads(base64.b64decode(npu.read_onnx(args.onnx)[3]['output_slices']))['action'].start
  weights = sum(calibration[f'q8.{name}'].size for name in chosen)
  report(f'{args.calibration}: {weights / 1e6:.2f} M weights with 8 bits. {len(args.test)} test drives', full, have, lateral)


if __name__ == '__main__':
  main()
