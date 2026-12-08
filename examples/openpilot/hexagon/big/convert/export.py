"""Write the integer network for the DSP program: export.py big_driving_tinygrad.pkl big.bin [URL]

Needs weights.pt, vision.pt, policy.pt and heads.pt. Writes big.bin, and its description big.json for openpilot. URL: where openpilot finds big.bin."""

import hashlib, json, re, sys
from pathlib import Path
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))
import compile_npu as npu
import sim
from model import BLOCKS, SLICES

n = lambda x: x.detach().cpu().double().numpy()


def halves(v):
  """Channel parameters as vectors of halfwords: 32 channels, each for two sites"""
  return np.repeat(np.asarray(v).reshape(-1, 32), 2, 1).astype(np.int64).astype(np.uint16)


def weight_tiles(w):
  """(outputs, inputs) bytes to tiles: byte k/4*128 + c*4 + k%4 for input k and output c"""
  out, inputs = w.shape
  return w.astype(np.int8).reshape(out // 32, 32, inputs // 32, 8, 4).transpose(0, 2, 3, 1, 4).reshape(out // 32, inputs // 32, 1024)


def lut_vector(values):
  v, e = np.zeros((32, 2), np.int16), np.arange(64)
  v[(e & 15) + 16 * (e >> 4 & 1), e >> 5] = values
  return v.reshape(-1)


class File:
  def __init__(self):
    self.params, self.data, self.list, self.size, self.second = [], [], [], 0, []

  def add(self, *xs):
    for x in xs:
      b = np.asarray(x).tobytes()
      self.params.append(b + bytes(-len(b) % 128))

  def matrix(self, L, order=None, repeat=1):
    """The chunks of a matrix product. order: the input of each column. repeat: the DSP reads them again for each band."""
    if hasattr(L, 'hi'):  # two passes: the tiles of the high and the low bytes in turn
      q = np.stack([n(L.hi).reshape(-1, 32, L.hi.shape[1]), n(L.lo).reshape(-1, 32, L.hi.shape[1])], 1).reshape(-1, L.hi.shape[1])
      turn = lambda a, b: np.stack([n(a).reshape(-1, 32), n(b).reshape(-1, 32)], 1).reshape(-1)
      return self.pieces(q, turn(L.e, L.e - 8), turn(L.m, L.m), turn(L.bh, L.bl), repeat)
    q = n(L.q)
    k = q.shape[1] // 2 if L.wide else q.shape[1]
    if order is not None:
      q = np.concatenate([q[:, order]] + ([q[:, k + order]] if L.wide else []), 1)
    self.pieces(q, n(L.e), n(L.m), n(L.b), repeat)

  def pieces(self, q, e, m, b, repeat):
    assert np.abs(b - 128 * q.sum(1)).max() < 2**31 and e.min() >= 0 and e.max() < 32
    words = (
      np.stack([(e.astype(np.int64) << 10 | m.astype(np.int64)), (b - 128 * q.sum(1)).astype(np.int64)]).reshape(2, -1, 32).transpose(1, 0, 2).astype(np.int32)
    )  # out tile, 2, 32
    w = weight_tiles(q)
    tiles = w.shape[1]
    if tiles % 2:
      w = np.pad(w, ((0, 0), (0, 1), (0, 0)))
    made, segments = [], -(-tiles // 64)
    if segments == 1:
      per = 64 // w.shape[1]
      made = [w[i : i + per].tobytes() + words[i : i + per].tobytes() for i in range(0, len(w), per)]
    else:
      for i in range(len(w)):
        made += [w[i, 64 * s : 64 * s + 64].tobytes() + (words[i].tobytes() if s == 0 else b'') for s in range(segments)]
    first = len(self.list)
    for c in made:
      self.list.append((self.size, len(c)))
      self.data.append(c)
      self.size += len(c)
    self.list += self.list[first:] * (repeat - 1)

  def norm(self, m):
    C = len(m.I)
    h = np.zeros(32, np.float32)
    h[:4] = 1 / C, float(m.eps), float(m.kg), float(m.km)
    h = h.view(np.int32)
    h[4] = int(m.R)
    self.add(h, np.stack([halves(n(m.f)), halves(n(m.I))], 1))

  def gelu(self, g, hidden):
    p, po, t = (n(x)[::32].astype(int) for x in (g.p, g.po, g.shift))
    up = po - p
    v = np.zeros((hidden // 32, 8), np.int32)
    v[:, 0], v[:, 1], v[:, 2], v[:, 3], v[:, 4], v[:, 5] = (
      t,
      n(g.limit)[::32],
      n(g.size)[::32],
      n(g.zero)[::32] + 32768,
      np.maximum(up, 0),
      np.where(up < 0, 2.0 ** (15 + up), 0),
    )
    return v

  def write(self, path):
    params, table = b''.join(self.params), np.array(self.list + self.second, np.uint32).tobytes()
    h = np.zeros(32, np.uint32)
    h[:8] = 0x31474942, len(params), len(self.list) + len(self.second), self.size, *self.offsets, len(self.second)
    with open(path, 'wb') as f:
      f.write(h.tobytes() + params + table + bytes(-len(table) % 128))
      [f.write(c) for c in self.data]
    print(
      path,
      f'{len(params) / 1e6:.1f} MB parameters, {self.size / 1e6:.1f} MB weights, {sum(s for _, s in self.list) / 1e6:.1f} MB per frame in {len(self.list)} chunks',
    )


def vision(f, L):
  f.add(np.stack([lut_vector(r) for t in (sim.gelu_table(sim.gelu_tanh_h), L['stages.0.blocks.0.gelu'].table) for r in n(t)]))
  f.norm(L['stem.1'])
  (a, b), _ = L['stem.x']
  f.add(np.stack([halves(np.minimum(n(a), 32767)), halves(n(b))], 1))
  order = np.array([(2 * k + i // 4) * 16 + i % 4 * 4 + x for k in range(12) for i in (0, 4, 2, 6, 1, 5, 3, 7) for x in range(4)])
  f.matrix(L['stem.0'], order, 16)

  def block(s, b):
    t, C = f'stages.{s}.blocks.{b}.', 256 << s
    h = np.zeros(32, np.int32)
    f.add(np.concatenate([h, f.gelu(L[t + 'gelu'], 4 * C).reshape(-1)]))
    f.norm(L[t + 'norm'])
    d = L[t + 'conv_dw']
    q = np.pad(n(d.q), ((0, 0), (0, 0), (1, 0))).reshape(-1, 32, 28, 2).transpose(0, 2, 1, 3).astype(np.int16)  # channel tile, 7 x 4 pairs, channel, 2
    f.add(
      np.concatenate(
        [q.reshape(len(q), -1).view(np.int32), n(d.bias).reshape(-1, 32).astype(np.int64).astype(np.int32), n(d.shift).reshape(-1, 32).astype(np.int32)], 1
      )
    )

  def weights(s, b, bands):
    first = len(f.list)
    [f.matrix(L[f'stages.{s}.blocks.{b}.mlp.{k}']) for k in ('fc1', 'fc2')]
    f.list += f.list[first:] * (bands - 1)

  for s, b in BLOCKS:
    if b == 0 and s:
      C = 128 << s
      f.norm(L[f'stages.{s}.downsample.0'])
      order = np.array([c * 4 + k for k in range(4) for c in range(C)])
      f.matrix(L[f'stages.{s}.downsample.1'], order, 4 if s == 1 else 1)
    block(s, b)
    weights(s, b, (16, 4, 1, 1)[s])
  f.norm(L['head.norm'])
  f.matrix(L['head.fc'])


# ***** policy *****
def policy(f, P, w, narrow_weights):
  """P: layers of policy.py. w: weights in floating point. narrow_weights: layers of heads.py"""
  W = lambda k: w[k].double().cpu().numpy()

  def mlp(name):
    L = P[name]
    f.norm(L.norm)
    f.add(np.concatenate([np.zeros(32, np.int32), f.gelu(L.gelu, 1024).reshape(-1)]))
    f.matrix(L.fc)
    f.matrix(L.proj)

  offsets = []
  for side in ('off_policy', 'on_policy'):
    offsets.append(sum(map(len, f.params)))
    t = side + '.temporal_summarizer.'
    mlp(t + 'mlp1')
    mlp(t + 'mlp2')
    f.add(halves(n(P[t + 'scale'])))
    f.add(n(P[t + 'pos']).reshape(9, 16, 2, 16, 32).transpose(0, 3, 1, 4, 2).astype(np.int16))  # frame, channel tile, site pair, channel, site
    for i in range(4):
      a = P[f'{t}transformer.layers.{i}.attention']
      f.norm(a.norm)
      h = np.zeros(32, np.int32)
      h[:4] = a.e, a.m, a.b, a.shift
      f.add(h)
      for q in (a.qn, a.kn):
        h = np.zeros(32, np.float32)
        h[:2] = float(q.eps), float(q.kg)
        h = h.view(np.int32)
        h[2] = q.R
        f.add(h, halves(n(q.f)), halves(n(q.B)))
      k = len(f.list)
      f.matrix(a.attn)
      parts = len(f.list) - k
      f.matrix(a.proj)
      mlp(f'{t}transformer.layers.{i}.mlp')
      f.second += f.list[k:] if i < 3 else f.list[k + parts // 3 : k + parts]  # the last layer only needs the keys and values of old frames
  offsets.append(sum(map(len, f.params)))
  fl = lambda x: np.asarray(x, np.float32)
  T = P['off_policy.temporal_summarizer.transformer.layers.0.attention'].T
  f.add(np.repeat(n(T).astype(np.int16)[:, None], 64, 1))
  f.add(fl(npu.curve(npu.gelu_tanh, 6.0)), fl(npu.curve(lambda u: u / (1 + np.exp(u)), 16.0)))
  z = torch.zeros(1, 1, 512)
  for side in ('off_policy', 'on_policy'):
    t = side + '.temporal_summarizer.'
    f.add(halves(n(P[t + 'mlp2'].run(P[t + 'mlp1'].run(z)))[0, 0]))
  steps = [n(P['feature_step']), *(n(P[s + '.temporal_summarizer.step']) for s in ('off_policy', 'on_policy'))]
  f.add(*map(fl, steps))
  for side, st in zip(('off_policy', 'on_policy'), steps[1:]):
    t = side + '.temporal_summarizer.'
    f.add(fl(1 / st))
    [
      f.add(fl(W(f'{t}{k}.net.0.weight').T), fl(W(f'{t}{k}.net.0.bias')), fl(W(f'{t}{k}.net.2.weight').T))
      for k in ('desire_encoder', 'traffic_encoder', 'action_t_encoder')
    ]
  # output networks: single-precision layers with 16-bit weights, as in compile_npu.py
  npu.SLOT = 66 << 10
  S = npu.Stream()
  p, h = 'point_policy.', 'off_policy.temporal_hydra.'

  def narrow(h):
    """8-bit weights: one pass of the matrix engine, two stores. The words and scales as in compile_npu.Stream.matrix"""
    q, r, bias = (h[k].double().numpy() for k in ('q', 'r', 'bias'))
    nt, kt = q.shape[0] // 32, q.shape[1] // 32
    words = lambda e, b: np.stack([np.full(len(q), e << 10, np.int64), b.astype(np.int64)], 1).reshape(nt, 32, 2).transpose(0, 2, 1)
    sets = [words(7, -128 * q.sum(1) + (1 << 24)), words(16, -128 * q.sum(1)), words(0, 0 * r)]
    tail = np.concatenate(
      [
        np.concatenate(sets, 1).astype(np.int32).reshape(nt, -1).view(np.float32),
        r.astype(np.float32).reshape(nt, 32),
        bias.astype(np.float32).reshape(nt, 32),
      ],
      1,
    )
    planes = weight_tiles(q).reshape(nt, -1)
    per = npu.SLOT // (kt * 1024 + 1024)
    S.chunks += [planes[i : i + per].tobytes() + tail[i : i + per].tobytes() for i in range(0, nt, per)]

  def net(name):
    S.add(W(name + '.norm.weight'), W(name + '.norm.bias'))
    narrow(narrow_weights[name + '.c_fc'])
    narrow(narrow_weights[name + '.c_proj'])

  def last(names):
    S.matrix(np.concatenate([W(k + '.weight') for k in names]), np.concatenate([W(k + '.bias') for k in names]))

  net(p + 'summarizer.mlp1')
  net(p + 'summarizer.mlp2')
  last([
    p + 'hydra.final_layer.' + k for k in ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'wide_from_device_euler', 'road_transform')
  ])
  net(p + 'hydra.head_mlp.pose')
  last([p + 'hydra.final_layer.pose'])
  S.add(W(p + 'hydra.scale_layer.pose.scale'))
  for k in ('plan', 'lead', 'lead_prob', 'desire_state'):
    net(f'{h}head_mlp.{k}')
    last([f'{h}final_layer.{k}'])
    if k in ('plan', 'lead'):
      S.add(W(f'{h}scale_layer.{k}.scale'))
  h = 'on_policy.temporal_hydra.'
  net(h + 'head_mlp.action')
  last([h + 'final_layer.action'])
  S.add(W(h + 'scale_layer.action.scale'))
  f.add(np.concatenate(S.params))
  for c in S.chunks:
    assert len(c) <= npu.SLOT
    f.list.append((f.size, len(c)))
    f.data.append(c)
    f.size += len(c)
  return offsets


def main(source, path, url=''):
  load = lambda name: torch.load(name, map_location='cpu', weights_only=False)
  V, P = load('vision.pt'), load('policy.pt')
  f = File()
  vision(f, V)
  if not torch.allclose(V['feature_step'], P['feature_step'], rtol=1e-6):
    raise ValueError('vision.pt and policy.pt do not belong together')
  f.offsets = policy(f, P, load('weights.pt'), load('heads.pt'))
  f.write(path)
  source_sha256, model_sha256 = (hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (source, path))
  info = {'source_sha256': source_sha256, 'url': url, 'size': Path(path).stat().st_size, 'model_sha256': model_sha256, 'output_slices': SLICES}
  text = re.sub(r'\[\s+(\d+),\s+(\d+)\s+\]', r'[\1, \2]', json.dumps(info, indent=2))
  Path(path).with_suffix('.json').write_text(text + '\n')


if __name__ == '__main__':
  main(*sys.argv[1:])
