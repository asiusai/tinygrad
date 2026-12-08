"""Ranges of every tensor of the vision network that the DSP stores: writes ranges.pt"""

import torch
from images import files, images
from model import Big


class Ranges(Big):
  def add(self, key, **v):
    r = self.r.setdefault(key, {})
    for k, x in v.items():
      r[k] = torch.maximum(r[k], x) if k in r else x

  def norm(self, name, x):
    if name.startswith('vision'):
      d = tuple(range(x.ndim - 1))
      mu = x.mean(-1, keepdim=True)
      sd = (x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
      n = (x - mu) / sd
      self.add('in.' + name, peak=x.abs().amax(d), invsd=(1 / sd).max(), ratio=(mu / sd).abs().max())
      self.add('out.' + name, peak=n.abs().amax(d))
    return super().norm(name, x)

  def linear(self, name, x):
    y = super().linear(name, x)
    if name.startswith('vision'):
      d = tuple(range(y.ndim - 1))
      self.add('lin.' + name, top=y.amax(d), low=-y.amin(d))
    return y

  def done(self, name, x):
    self.add('x.' + name, peak=x.abs().amax((0, 1, 2)))
    return x


if __name__ == '__main__':
  paths = files('calibration')
  with torch.no_grad():
    m = Ranges()
    m.r = {}
    for i in range(0, len(paths), 60):
      for x in images(paths[i : i + 60], (0, 8)).split(32):
        m.vision(x)
  torch.save({k: {a: b.cpu() for a, b in v.items()} for k, v in m.r.items()}, 'ranges.pt')
