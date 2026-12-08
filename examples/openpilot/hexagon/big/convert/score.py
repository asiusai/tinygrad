"""Compare the DSP with full precision: score.py FILE.npz... (from openpilot's check_npu.py --outputs)"""

import sys
import numpy as np
import torch
from images import controls
from model import SLICES, Big

MAX_ERROR, MAX_LATERAL = 0.5, 0.05  # percent of all outputs, and m/s^2


def full_precision(m, x):
  """x: (frames, 2, 6, 128, 256). Everything before the first frame is zero."""
  p = torch.cat([torch.zeros_like(x[:4]), x])
  img = torch.stack([p[:-4], p[4:]], 2).reshape(len(x), 24, 128, 256)
  f = torch.cat([m.vision(b) for b in img.split(40)])
  f = torch.cat([torch.zeros(32, 32, 512, device=m.d), f])
  y = []
  for i in range(0, len(x), 40):
    n = min(40, len(x) - i)
    y.append(m.policy(torch.stack([f[i + k : i + k + 33 : 4] for k in range(n)]), *controls(n, m.d)))
  return torch.cat(y).cpu().numpy().astype(float)


def show(title, y, full):
  e = y - full
  error, lateral = 100 * np.linalg.norm(e) / np.linalg.norm(full), np.abs(e[:, 2062]).max()
  print(
    f'{title}: {len(y)} frames, error of all outputs {error:.3f} %, lateral acceleration error max {lateral:.4f} rms {e[:, 2062].std():.4f} m/s^2', flush=True
  )
  return error < MAX_ERROR and lateral < MAX_LATERAL


if __name__ == '__main__':
  found = []
  with torch.no_grad():
    m = Big()
    for path in sys.argv[1:]:
      with np.load(path) as data:
        found.append((data['outputs'].astype(float), full_precision(m, torch.from_numpy(data['pixels']))))
        show(path, *found[-1])
  y, full = (np.concatenate(v) for v in zip(*found))
  good = show('all', y, full)
  print(' '.join(f'{k}:{100 * np.linalg.norm((y - full)[:, i:j]) / np.linalg.norm(full[:, i:j]):.2f}' for k, (i, j) in SLICES.items()))
  sys.exit(0 if good else 1)
