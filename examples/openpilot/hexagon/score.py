#!/usr/bin/env python3
"""Compare the small driving model on the DSP with full precision: score.py MODEL.onnx OUTPUTS DRIVE.npz... [--full FOLDER]

DRIVE.npz: drive files of export_images.py from drives that the conversion did not see. OUTPUTS: the folder of openpilot's
check_npu.py --drives for the same files on a device. Prints one line for each folder of drive files, and one for all.
--full keeps the full-precision outputs in a folder: they take a minute per drive. Needs onnx and onnxruntime.
"""
import argparse
import base64
import pickle
import sys
from pathlib import Path

import numpy as np
import onnx
sys.path.insert(0, str(Path(__file__).parent))
import compile_npu as npu
import quantize_policy as policy

MAX_ERROR, MAX_LATERAL = 0.5, 0.05  # percent of all outputs, and m/s^2


def show(title, y, full, lateral):
  e = y - full
  error, largest = 100 * np.linalg.norm(e) / np.linalg.norm(full), np.abs(e[:, lateral]).max()
  print(f'{title}: {len(y)} frames, error of all outputs {error:.3f} %, lateral acceleration error max {largest:.4f} rms {e[:, lateral].std():.4f} m/s^2', flush=True)
  return error < MAX_ERROR and largest < MAX_LATERAL


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('onnx', type=Path)
  parser.add_argument('outputs', type=Path)
  parser.add_argument('drives', nargs='+', type=Path)
  parser.add_argument('--full', type=Path)
  args = parser.parse_args()
  kept = {p: args.full / f'{p.stem}.npy' for p in args.drives} if args.full else {}
  missing = [p for p in args.drives if p not in kept or not kept[p].is_file()]
  found = dict(zip(missing, (y[0] for y in policy.run(policy.outputs, [policy.float32(onnx.load(args.onnx))], missing)), strict=True)) if missing else {}
  if args.full:
    args.full.mkdir(parents=True, exist_ok=True)
    for p, y in found.items():
      np.save(kept[p], y)
  lateral = pickle.loads(base64.b64decode(npu.read_onnx(args.onnx)[3]['output_slices']))['action'].start
  groups: dict[str, list] = {}
  for p in args.drives:
    full = found[p] if p in found else np.load(kept[p])
    groups.setdefault(p.parent.name, []).append((np.load(args.outputs / f'{p.stem}.npy')[policy.WARM:].astype(np.float64), full))
  for name, pairs in groups.items() if len(groups) > 1 else ():
    show(name, *(np.concatenate(v) for v in zip(*pairs, strict=True)), lateral)
  good = show('all', *(np.concatenate(v) for v in zip(*(pair for pairs in groups.values() for pair in pairs), strict=True)), lateral)
  sys.exit(0 if good else 1)


if __name__ == '__main__':
  main()
