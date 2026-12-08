"""The integer arithmetic of the DSP for the vision network of the big model, and the builders of its layers.
All stored tensors are 16-bit. Here they are signed codes d (the DSP stores d + 32768 for the matrix engine)."""

import torch, math
import torch.nn.functional as F
from model import BLOCKS, Big

EXACT = False  # True: double precision, the same bits as the DSP


def wide(x):
  return x.double() if EXACT else x.float()


def sat(x):
  return x.clamp(-32768, 32767)


def mul15(a, b):
  return sat(torch.floor((wide(a) * b * 2 + 32768) / 65536))  # vmpy(Vh,Vh):<<1:rnd:sat


# ***** matrix engine *****
def gptq(K, H, scale, lo=-128, hi=127, damp=1e-3, block=256):
  """Integers Q with K ~ Q * scale[:, None]. H: covariance of the inputs in the same units. Minimizes (K - Q scale) H (K - Q scale)^T row by row."""
  n = K.shape[1]
  d = H.diag()
  order = (d / d.max() + 1).argsort(descending=True)
  inv = order.argsort()
  W = K[:, order].clone()
  H = H[order][:, order].double().cpu()
  H.diagonal().add_(damp * d.mean().double().cpu() + 1e-12)  # on the CPU: PyTorch for the 7900 XTX crashes here
  U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float().to(K.device)
  Q = torch.zeros_like(W)
  s = scale
  for a in range(0, n, block):
    b = min(n, a + block)
    w, u = W[:, a:b], U[a:b, a:b]
    E = torch.zeros_like(w)
    for i in range(b - a):
      q = (w[:, i] / s).round().clamp(lo, hi)
      Q[:, a + i] = q
      e = (w[:, i] - q * s) / u[i, i]
      E[:, i] = e
      if i + 1 < b - a:
        w[:, i + 1 :] -= e[:, None] * u[i, i + 1 :][None]
    if b < n:
      W[:, b:] -= E @ U[a:b, b:]
  return Q[:, inv]


def up(value):
  """Round a positive multiplier up to 2^e * (1 + m/1024)."""
  e = torch.floor(torch.log2(value))
  m = torch.ceil((value / 2.0**e - 1) * 1024 - 1e-6)
  return 2.0**e * (1 + m / 1024)


def split(S):
  """Multiplier (output codes per unit of sum) to the fields e and m: S = 2^(e-24) (1 + m/1024)"""
  e = torch.floor(torch.log2(S * (1 + 1e-7)))
  m = torch.round((S / 2.0**e - 1) * 1024)
  return e + 24, m


class Double:
  """16-bit weights in two passes: high bytes, and low bytes as a correction around the code `center`"""

  def run(self, d):
    shape = d.shape[:-1]
    x = wide(d.reshape(-1, d.shape[-1]))
    y = 0
    for q, b, e in ((self.hi, self.bh, self.e), (self.lo, self.bl, self.e - 8)):
      t = torch.floor(x @ wide(q).T.contiguous() / 256) + wide(b)
      y = y + torch.floor(torch.floor(t * 2.0 ** (wide(e) - 8)) * (1024 + wide(self.m)) / 2.0**18).clamp(0, 65535)
    return (y.clamp(0, 65535) - 32768).float().reshape(*shape, -1)


def double(K, bias, step_out, mean, zero_out, H):
  m = Double()
  step_out = torch.as_tensor(step_out, device=K.device, dtype=torch.float32).expand(K.shape[0])
  S = up((K.abs().amax(1).clamp(min=1e-20) / 127.0 / step_out).double()).clamp(min=2.0**-15)
  r = (S * step_out).float()  # the low pass needs e >= 0: S >= 2^-16
  q = torch.round(K / r[:, None] * 256)
  m.hi = torch.floor((q + 128) / 256).clamp(-128, 127)
  m.lo = (q - 256 * m.hi).clamp(-128, 127)
  bias = bias + ((K - q / 256 * r[:, None]) @ mean)
  m.S, m.step = S.float(), step_out
  m.e, m.m = split(S)
  # The high pass cannot go below 0: results below the center are lost. The low pass needs room for its mean and ten standard deviations.
  room = ((m.lo @ mean).abs() + 10 * ((m.lo @ H) * m.lo).sum(1).clamp(min=0).sqrt()).double() * S / 256 + 16
  center = torch.minimum(room.clamp(max=8192.0), S * 2.0**29)
  m.bh = torch.round((bias.double() / step_out + 32768 + zero_out - center) / (S * 256))
  rest = bias.double() / step_out + 32768 + zero_out - m.bh * S * 256
  m.bl = torch.round((rest + 1.0) / S + 0.5)
  return m


class Matrix:
  """q: (out, in) int8 values. S: output codes per unit of sum. 16-bit weights have twice the inputs: the codes, then the codes / 256."""

  def run(self, d):
    if self.wide:
      d = torch.cat([d, torch.floor((d + 128) / 256)], -1)
    shape = d.shape[:-1]
    D = wide(d.reshape(-1, d.shape[-1])) @ wide(self.q).T.contiguous()
    t = torch.floor(D / 256) + wide(self.b)
    y = torch.floor(torch.floor(t * 2.0 ** (wide(self.e) - 8)) * (1024 + wide(self.m)) / 2.0**18)
    return (y.clamp(0, 65535) - 32768).float().reshape(*shape, -1)


def matrix(K, bias, step_out, H, mean, bits16=False, zero_out=0.0):
  """K: value per input code. bias: value. step_out: value per output code. H, mean: covariance and mean of the input codes. zero_out: signed output code of the value 0."""
  m = Matrix()
  m.wide = bits16
  step_out = torch.as_tensor(step_out, device=K.device, dtype=torch.float32).expand(K.shape[0])
  S = up((K.abs().amax(1).clamp(min=1e-20) / (127.49 if not bits16 else 127.0) / step_out).double()).clamp(min=2.0**-22)
  r = (S * step_out).float()
  if bits16:
    q = torch.round(K / r[:, None] * 256)
    hi = torch.floor((q + 128) / 256).clamp(-128, 127)
    m.q = torch.cat([hi, (q - 256 * hi).clamp(-128, 127)], 1)
    eff = q / 256
  else:
    m.q = eff = gptq(K, H, r)
  bias = bias + ((K - eff * r[:, None]) @ mean)
  m.S, m.step = S.float(), step_out
  m.e, m.m = split(S)
  unit = S * 256  # output codes per unit of t
  m.b = torch.round((bias.double() / step_out + 32768 + zero_out + 0.5) / unit + 0.5)  # the two floors
  return m


# ***** vector units *****
class Depthwise:
  def run(self, d, h, w):
    """(n, sites, c) signed codes"""
    n, s, c = d.shape
    x = F.pad(d.reshape(n, h, w, c).permute(0, 3, 1, 2), (3, 3, 3, 3))
    q = self.q[:, None]
    y = F.conv2d(wide(x), wide(q), groups=c) if h * w > 512 or EXACT else self.fast(d, h, w).permute(0, 2, 1).reshape(n, c, h, w)
    return sat(torch.floor((y + wide(self.bias)[None, :, None, None]) / 2.0 ** wide(self.shift)[None, :, None, None])).flatten(2).permute(0, 2, 1).float()

  def fast(self, d, h, w):
    if getattr(self, 'full', None) is None:
      c = len(self.q)
      full = torch.zeros(c, h, w, h + 6, w + 6, device=d.device)
      for i in range(h):
        for j in range(w):
          full[:, i, j, i : i + 7, j : j + 7] = self.q
      self.full = full[:, :, :, 3:-3, 3:-3].reshape(c, h * w, h * w).contiguous()
    return torch.bmm(self.full, d.permute(2, 1, 0).contiguous()).permute(2, 1, 0)


def depthwise(w, bias, step_in, step_out):
  """w: (c, 1, 7, 7)"""
  m = Depthwise()
  k = w[:, 0] * (step_in / step_out)[:, None, None]
  peak, total = k.abs().amax((1, 2)).clamp(min=1e-9), k.abs().sum((1, 2)).clamp(min=1e-9)
  m.shift = torch.floor(torch.log2(torch.minimum(32767 / peak, 65000 / total))).clamp(max=24)
  s = 2.0**m.shift
  m.q = torch.round(k * s[:, None, None])
  m.bias = torch.round((bias / step_out + 0.5) * s)
  m.step = step_out
  m.full = None
  return m


def root(x):
  """1 / sqrt(x) with ordinary single-precision operations"""
  y = (0x5F375A86 - (x.contiguous().view(torch.int32) >> 1)).view(torch.float32)
  h = 0.5 * x
  for _ in range(2):
    y = y * (1.5 - h * (y * y))
  return y


class Norm:
  """out = (d * G + M * I) >> R per site, with G and M from the statistics of the site. The output code is (x - mean) / sd / (tau * step)."""

  def gains(self, d):
    r = mul15(d, self.f)
    inv = 1.0 / d.shape[-1]  # single precision in the order of the DSP program
    mean, var = wide(r).sum(-1).float() * inv, (wide(r) * wide(r)).sum(-1).float() * inv
    var = var - mean * mean
    y = root(var + self.eps)
    return torch.round(y * self.kg).clamp(-32767, 32767), torch.round(-(mean * y) * self.km).clamp(-32767, 32767)

  def run(self, d):
    G, M = self.gains(d)
    return sat(torch.floor((wide(d) * G[..., None] + wide(M)[..., None] * self.I + 2.0 ** (self.R - 1)) / 2.0**self.R)).float()


def norm(step, tau, inv, off):
  """inv: largest 1 / sd of a site. off: largest |mean| / sd"""
  m = Norm()
  top, low = step.max(), step.min()
  m.step = step
  m.tau = tau
  m.R = R = min(15, math.floor(math.log2(32767 / ((inv / tau).item() * 1.25))))
  span = 32767.0  # largest I. Give M as many bits as possible, but keep 10 bits for I.
  while span > 1024 and 2.0**R * (off / (tau * low)).item() / (span / 2) * 1.25 < 32767:
    span = (span + 1) / 2 - 1 if span == 32767.0 else span / 2
  if 2.0**R * (off / (tau * low)).item() / span * 1.25 >= 32767:
    raise ValueError('The mean of a norm does not fit')
  m.f = torch.round(step / top * 4096)
  u = 8 * top
  m.eps = (1e-5 / u**2).float()
  m.I = torch.round(low / step * span)
  m.kg = (2.0**R / (tau * u)).float()
  m.km = (2.0**R / (tau * low) / span).float()
  return m


GELU_H = lambda u: u * 0.5 * torch.erfc(u / 2**0.5)


def gelu_tanh_h(u):
  return u * 0.5 * (1 - torch.tanh((2 / math.pi) ** 0.5 * (u + 0.044715 * u**3)))


def gelu_table(h):
  """64 segments of h(u) on 0..4, value 2^-17 per code: base and slope (per segment), best line in each segment"""
  t = torch.linspace(0, 1, 65, dtype=torch.float64)
  A = torch.stack([torch.ones(65, dtype=torch.float64), t], 1)
  c = []
  for s in range(64):
    c.append(torch.linalg.lstsq(A, (h((s + t) / 16) * 2**17)[:, None]).solution[:, 0])
  return torch.round(torch.stack(c, 1)).float()


class Gelu:
  """Input 2^-p, output 2^-po per code, for each channel (the same in a tile of 32). gelu(x) = max(x, 0) - h(|x|). Signed output code of 0: zero."""

  def run(self, d):
    a = torch.minimum(d.abs(), self.limit) * 2.0**self.shift
    i = torch.floor(a / 512)
    f = (a - 512 * i) * 64
    T = self.table
    v = T[0][i.long()] + mul15(T[1][i.long()], f).float()
    pos = d.clamp(min=0)
    up_ = self.po - self.p
    pos = torch.where(up_ >= 0, pos * 2.0**up_, torch.floor((pos * 2.0 ** (16 + up_) + 32768) / 65536))
    return (pos + self.zero + 32768 - mul15(v, self.size)).clamp(0, 65535) - 32768


def gelu(p, po, h=GELU_H):
  m = Gelu()
  m.p, m.po = p, po
  m.shift = 13 - p
  m.limit = torch.floor(32767 / 2.0**m.shift)
  m.table = gelu_table(h).to(p.device)
  m.size = 2.0 ** (15 - 17 + po)
  m.zero = torch.ceil(0.1701 * 2.0**po) + 1 - 32768
  return m


# ***** vision network *****
def run(L, img, d, tap=lambda name, x: None):
  """Features of images with the integer network"""
  px = Big.patches(img.to(d).float().permute(0, 2, 3, 1), 4).flatten(1, 2)
  N = L['stem.1'].run(L['stem.0'].run(px * 256 - 32768))
  (a, b), sx = L['stem.x']
  D = sat(mul15(N, a) + b).float()
  tap('stem', D)
  h, w = 32, 64
  for s, i in BLOCKS:
    if i == 0 and s:
      nm = L[f'stages.{s}.downsample.0']
      N = nm.run(D)
      D = L[f'stages.{s}.downsample.1'].run(Big.patches(N.reshape(-1, h, w, N.shape[-1]), 2).flatten(1, 2))
      h, w = h // 2, w // 2
      tap(f'down{s}', D)
    n = f'stages.{s}.blocks.{i}.'
    Z = L[n + 'conv_dw'].run(D, h, w)
    tap(n + 'z', Z)
    N = L[n + 'norm'].run(Z)
    tap(n + 'n', N)
    H = L[n + 'gelu'].run(L[n + 'mlp.fc1'].run(N))
    tap(n + 'h', H)
    D = sat(D + L[n + 'mlp.fc2'].run(H))
    tap(n + 'x', D)
  y = L['head.fc'].run(L['head.norm'].run(D))
  tap('features', y)
  return y * L['feature_step']
