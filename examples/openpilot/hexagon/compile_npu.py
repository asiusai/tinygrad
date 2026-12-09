#!/usr/bin/env python3
"""Convert the stock ONNX models for the Hexagon DSP, on a PC: compile_npu.py driving|monitoring MODEL.onnx CALIBRATION.npz FOLDER PINS.json

The weights keep their values: they become 16-bit integers in the memory layout of the DSP program, or the 8-bit integers of quantize_policy.py.
The calibration file has the activation ranges of each layer from recorded drives, and small offset corrections.
It belongs to one ONNX file. Any other file is an error: each new model needs its own calibration and tests.
FOLDER gets the model file and a copy of the calibration file. Upload both to URL. PINS.json is openpilot's models/driving_npu/models.json:
it gets their addresses and hashes.
"""
import argparse
import base64
import hashlib
import json
import pickle
import re
from math import erfc, pi
from pathlib import Path

import numpy as np

URL = 'https://huggingface.co/karelnagel/openpilot-npu/resolve/main/'       # the folder of the model files

# ***** ONNX *****

TYPES = {1: np.float32, 2: np.uint8, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}


def fields(data):
  """(number, value) of each field in a protobuf message. A value is an integer or bytes."""
  at = 0

  def varint():
    nonlocal at
    value = shift = 0
    while True:
      byte = data[at]
      at += 1
      value |= (byte & 127) << shift
      shift += 7
      if byte < 128:
        return value

  while at < len(data):
    tag = varint()
    if tag & 7 == 0:
      yield tag >> 3, varint()
    else:
      size = {1: 8, 2: 0, 5: 4}[tag & 7] or varint()
      yield tag >> 3, data[at:at + size]
      at += size


def grouped(data):
  found: dict[int, list] = {}
  for number, value in fields(data):
    found.setdefault(number, []).append(value)
  return found


def packed(values):
  """Repeated integers: one field for each, or one packed field"""
  found = []
  for value in values:
    if isinstance(value, int):
      found.append(value)
      continue
    number = shift = 0
    for byte in value:
      number |= (byte & 127) << shift
      shift += 7
      if byte < 128:
        found.append(number)
        number = shift = 0
  return found


def tensor(data):
  f = grouped(data)
  dtype, shape = TYPES[f[2][0]], packed(f.get(1, []))
  if 9 in f:
    values = np.frombuffer(f[9][0], dtype)
  elif 7 in f:
    values = np.array(packed(f[7]), np.uint64).astype(np.int64)
  elif 5 in f:
    values = np.array(packed(f[5]), np.uint64).astype(np.int64).astype(dtype)
  elif 4 in f:
    values = np.frombuffer(b''.join(f[4]), np.float32)
  else:
    values = np.zeros(0, dtype)
  return bytes(f[8][0]).decode(), values.reshape(shape)


def attribute(data):
  """The name and the integers or the text of a node attribute"""
  f = grouped(data)
  return bytes(f[1][0]).decode(), packed(f.get(8, f.get(3, []))) or b''.join(f.get(4, [])).decode(errors='replace')


def read_onnx(path):
  """Weights in the order of their first use, the nodes (operation, inputs, outputs, attributes), a hash of the structure, and the metadata.
  The structure has all operations, connections, shapes and small constants, but no names and no weight values."""
  model = grouped(memoryview(path.read_bytes()))
  graph = grouped(model[7][0])
  stored = dict(tensor(t) for t in graph[5])
  known = {bytes(grouped(v)[1][0]).decode(): f'input {i}' for i, v in enumerate(graph[11])}
  weights, nodes, structure = {}, [], hashlib.sha256()
  for i, node in enumerate(map(grouped, graph[1])):
    operation, inputs, outputs = bytes(node[4][0]).decode(), *([bytes(x).decode() for x in node.get(k, [])] for k in (1, 2))
    nodes.append((operation, inputs, outputs, dict(map(attribute, node.get(5, [])))))
    line = [operation, *sorted(bytes(a).hex() for a in node.get(5, []))]
    for name in inputs:
      if name in stored and name not in weights:
        x = weights[name] = stored[name]
        known[name] = f'weight {len(weights)}'
        line.append(f'{x.dtype} {x.shape} {x.tolist() if x.dtype.kind != "f" or x.size == 1 else ""}')
      line.append(known[name] if name else '')
    known |= {name: f'node {i}.{k}' for k, name in enumerate(outputs)}
    structure.update('\n'.join([*line, '']).encode())
  metadata = {bytes(f[1][0]).decode(): bytes(f[2][0]).decode() for f in map(grouped, model.get(14, []))}
  return weights, nodes, structure.hexdigest(), metadata


# ***** tables *****

GELU_RANGE, GELU_UNIT = 6.0, 0.17 / 32000
SEGMENT = np.linspace(0, 1, 65)
BASIS = np.stack([np.ones(65), SEGMENT, SEGMENT * SEGMENT], 1)


def gelu_erf(u):
  return u * 0.5 * np.vectorize(erfc)(u / 2**0.5)


def gelu_tanh(u):
  return u * 0.5 * (1 - np.tanh((2 / pi)**0.5 * (u + 0.044715 * u**3)))


def lut_vector(values):
  """64 halfwords in vlut16 order: entry e is in word (e & 15) + 16 * (e >> 4 & 1), half e >> 5."""
  v, e = np.zeros((32, 2), np.int16), np.arange(64)
  v[(e & 15) + 16 * (e >> 4 & 1), e >> 5] = values
  return v.reshape(-1)


def segments(h, limit, unit):
  """Base, slope and curve of h(u) on 64 segments"""
  c = np.stack([np.linalg.lstsq(BASIS, h((s + SEGMENT) * limit / 64) / unit, rcond=None)[0] for s in range(64)], 1)
  return np.concatenate([lut_vector(np.round(r).astype(np.int64)) for r in c])


def curve(h, limit):
  """The table for floating-point layers: the segments, then the range and the unit"""
  unit = np.abs(h(np.linspace(0, limit, 4097))).max() / 32000
  last = np.zeros(32, np.float32)
  last[:2] = limit, unit
  return np.concatenate([segments(h, limit, unit).view(np.float32), last])


def curves():
  return np.concatenate([curve(gelu_erf, 6.0), curve(gelu_tanh, 6.0), curve(lambda u: u / (1 + np.exp(u)), 16.0), curve(lambda u: 1 / (1 + np.exp(u)), 16.0)])


# ***** integer layers *****

LOW_CENTER, LOW_CODES = 2**27, 8192      # the low bytes of the weights add a correction around this sum, but at most at this output code


def halves(values):
  """Channel parameters as halfword vectors: 32 channels, each for two sites"""
  return np.repeat(values.reshape(-1, 32), 2, 1).astype(np.int64).astype(np.uint16)


def hmx_scale(value):
  """Round a positive multiplier up to 2^e * (1 + m/1024), which the matrix engine applies exactly."""
  e = np.floor(np.log2(value))
  return 2.**e * (1 + np.ceil((value / 2.**e - 1) * 1024 - 1e-9) / 1024)


def scale_word(value):
  """out = floor(sum * 2^(e-15) * (1 + m/1024) / 512)"""
  value = value * 512
  e = np.floor(np.log2(value))
  m = np.round((value / 2**e - 1) * 1024)
  e, m = np.where(m == 1024, e + 1, e), np.where(m == 1024, 0, m)
  if not np.all((m >= 0) & (e + 15 >= 0) & (e + 15 < 32)):
    raise ValueError('A layer has a scale that the DSP cannot apply')
  return ((e + 15).astype(np.uint32) << 10) | m.astype(np.uint32)


def weight_tiles(w):
  """(outputs, inputs) bytes to tiles: byte k/4*128 + c*4 + k%4 for input k and output c"""
  out, inputs = w.shape
  return w.astype(np.int8).reshape(out // 32, 32, inputs // 32, 8, 4).transpose(0, 2, 3, 1, 4).reshape(out // 32, inputs // 32, 1024)


class Layers:
  """Convolution layers with 16-bit activations and weights. Activation code = value / step + 32768, or + zero after gelu.
  Each method adds its parameters to the output in execution order."""
  def __init__(self, weights, calibration, gelu, margin, floor):
    """floor(name): a channel keeps at least 1/floor of the largest range in its layer. Quiet channels can wake up on other roads."""
    def load(prefix):
      return {k.removeprefix(prefix): v.astype(np.float64) for k, v in calibration.items() if k.startswith(prefix)}
    self.w, self.mean, self.fix, self.margin = weights, load('mean.'), load('fix.'), margin
    self.peak = {k: np.maximum(v, v.max() / floor(k)) for k, v in load('peak.').items()}
    self.step: dict[str, np.ndarray] = {}
    self.zero: dict[str, np.ndarray] = {}
    self.integer: dict[str, dict] = {}         # the parameters of each layer, for calibrate.py
    self.parts = [segments(gelu, GELU_RANGE, GELU_UNIT)]

  def channel(self, *names):
    return np.maximum(np.max([self.peak[n] for n in names], 0), 1e-3) * self.margin / 32767

  def smooth(self, name):
    """Before gelu: leave room for its negative lobe."""
    return np.maximum(self.peak[name], 1.0) * self.margin / 32767

  def weights(self, name):
    return self.w[name + '.weight'].astype(np.float64), self.w[name + ('.bias' if name + '.bias' in self.w else '.weight_bias')].astype(np.float64)

  def pointwise(self, name, source, step_in, zero_in, step_out, mean, gain=None, order=None):
    """order: the input of each weight column, or -1 for an unused column"""
    w, bias = self.weights(source)
    if gain is not None:
      w, bias = w * gain[:, None, None, None], bias * gain
    k = w * step_in[None, :, None, None]                                                        # value per input code
    multiplier = hmx_scale(np.maximum(np.abs(k).max((1, 2, 3)) / 32639 / step_out, 2.**-24))    # output codes per weight code
    unit = (multiplier * step_out)[:, None, None, None]
    q = np.round(k / unit)
    low = (q + 128) % 256 - 128
    high = (q - low) / 256
    # Weight rounding moves the mean output. Correct it with the calibrated mean input.
    bias = bias - ((q * unit - k) * (mean / step_in)[None, :, None, None]).sum((1, 2, 3))
    zeros = np.broadcast_to(np.asarray(zero_in, np.float64), q.shape[1])[None, :, None, None]
    offset = bias / step_out - (q * zeros).sum((1, 2, 3)) * multiplier + 32768 + 1.0
    # The matrix engine cannot store negative results. The low pass is a correction around LOW_CENTER, which the high pass gives up.
    high_offset = offset + (low * zeros).sum((1, 2, 3)) * multiplier - np.minimum(LOW_CENTER * multiplier, LOW_CODES)
    b_high = np.round(high_offset / multiplier / 65536)
    b_low = np.round((offset - b_high * multiplier * 65536) / multiplier / 256) - self.fix.get(name, 0)
    self.step[name] = step_out
    self.integer[name] = dict(high=high, low=low, b_high=b_high, b_low=b_low, multiplier=multiplier)

    planes = []
    for x in (high, low):
      x = x.reshape(len(x), -1)
      if order is not None:
        x = np.where(order >= 0, x[:, order], 0)
      planes.append(weight_tiles(np.pad(x, ((0, 0), (0, -x.shape[1] % 64)))))                   # each plane starts at a 2 KB boundary
    words = [scale_word(multiplier * 256), b_high.astype(np.int64).astype(np.int32).view(np.uint32),
             scale_word(multiplier), b_low.astype(np.int64).astype(np.int32).view(np.uint32)]
    self.parts += [np.stack(words).reshape(4, -1, 32).transpose(1, 0, 2).astype(np.uint32), np.stack(planes, 1)]

  def depthwise(self, name, source, step_in, zero_in, step_out, mean):
    """Returns the order of the output channels."""
    w, bias = self.weights(source)
    channels, size = len(step_in), w.shape[-1]
    times = len(w) // channels
    k = w * np.repeat(step_in, times)[:, None, None, None] / step_out[:, None, None, None]      # output codes per input code
    # Each channel has its own shift. The products of 16-bit codes must fit in 32 bits.
    peak, total = np.maximum(np.abs(k).max((1, 2, 3)), 1e-9), np.maximum(np.abs(k).sum((1, 2, 3)), 1e-9)
    shift = np.minimum(np.floor(np.log2(np.minimum(32767 / peak, 65000 / total))), 24)
    scale = 2.**shift
    q = np.round(k * scale[:, None, None, None])
    bias = bias - (q / scale[:, None, None, None] - k).sum((1, 2, 3)) * np.repeat(mean / step_in, times) * step_out
    bias = np.round((bias / step_out + 0.5) * scale) - self.fix.get(name, 0)
    self.step[name] = step_out
    self.integer[name] = dict(q=q, bias=bias, shift=shift, zero=zero_in)

    # Two outputs per channel: output tile 2c+m holds the outputs m of the input channels of tile c.
    order = np.arange(len(q)) if times == 1 else np.arange(len(q)).reshape(-1, 32, times).transpose(0, 2, 1).reshape(-1)
    q = q[order, 0].astype(np.int64)
    zero = np.repeat(np.broadcast_to(np.asarray(zero_in, np.float64), channels) - 32768, times)[order]
    bias = bias[order] - q.sum((1, 2)) * zero
    if np.abs(bias).max() >= 2**31:
      raise ValueError(f'The offset of layer {name} does not fit in 32 bits')
    self.parts.append(np.stack([bias.reshape(-1, 32).astype(np.int32), shift[order].reshape(-1, 32).astype(np.int32), halves(zero).view(np.int32)], 1))
    # Halfword pairs for an even and for an odd site. The filter of an even site starts at an even site only with an even number of columns on the left.
    side = (1, 0) if size // 2 % 2 else (0, 1)
    pairs = [np.pad(q, ((0, 0), (0, 0), s)).reshape(-1, 32, size, (size + 1) // 2, 2).transpose(0, 2, 3, 1, 4) for s in (side, side[::-1])]
    self.parts.append(np.stack(pairs, 2).astype(np.int16))
    return order

  def gelu(self, name):
    """gelu(x) = max(x, 0) - h(|x|). The output step is half of the input step. The zero code leaves room for the negative lobe."""
    step = self.step[name] / 2
    self.zero[name] = np.ceil(0.1701 / step) + 2
    ratio = self.step[name] * 32768 / GELU_RANGE                        # table code per input code
    shift = np.clip(np.floor(np.log2(ratio)), 0, 14)
    gain = np.minimum(np.round((ratio / 2.**shift - 1) * 32768), 32767)  # the table code is a + a * gain
    limit = np.minimum(np.floor(32766 / ratio), 32767)
    values = (limit, shift, gain, np.round(GELU_UNIT / step * 32768), self.zero[name])
    self.integer[name + '.gelu'] = dict(zip(('limit', 'shift', 'gain', 'size', 'zero'), values, strict=True))
    self.parts.append(np.stack([halves(v) for v in values], 1))
    return step, self.zero[name], self.mean[name + '.gelu']

  def tobytes(self):
    return b''.join(p.tobytes() for p in self.parts)


# ***** floating-point layers *****

SLOT = 512 << 10     # one memory slot of the weight stream in the DSP program


class Stream:
  """Weight matrices in the order in which the DSP uses them, and the other parameters"""
  def __init__(self):
    self.chunks: list[bytes] = []
    self.params: list[np.ndarray] = []

  def matrix(self, w, bias=None, q8=None):
    """w: (outputs, inputs). q8: (weights, step of each row) with 8 bits, from quantize_policy.py. Otherwise the weights get 16 bits.
    The DSP reads the number of weight planes from the parameters."""
    n, k = w.shape
    w = np.pad(w.astype(np.float64), ((0, -n % 32), (0, -k % 64)))
    bias = np.zeros(len(w), np.float32) if bias is None else np.pad(bias.astype(np.float32), (0, -n % 32))
    nt, kt = w.shape[0] // 32, w.shape[1] // 32
    if q8 is None:
      step = np.maximum(np.abs(w).max(1), 1e-12) / 32639
      q = np.round(w / step[:, None]).astype(np.int64)
      low = (q + 128) % 256 - 128
      high = (q - low) // 256
      scale, planes = step * 256, [weight_tiles(high), weight_tiles(low)]
    else:
      # One pass of the matrix engine: the 8-bit weights take the place of the high bytes.
      high = np.pad(q8[0].astype(np.int64), ((0, -n % 32), (0, -k % 64)))
      low, scale = np.zeros_like(high), np.pad(q8[1].astype(np.float64), (0, -n % 32), constant_values=1.0)
      planes = [weight_tiles(high)]

    def words(e, b):
      return np.stack([np.full(len(w), e << 10, np.int64), b], 1).reshape(nt, 32, 2).transpose(0, 2, 1)
    sets = [words(7, -128 * high.sum(1) + (1 << 24)), words(16, -128 * high.sum(1)), words(11, -128 * low.sum(1) + (1 << 20))]
    tail = np.concatenate([np.concatenate(sets, 1).astype(np.int32).reshape(nt, -1).view(np.float32), scale.astype(np.float32).reshape(nt, 32),
                           bias.reshape(nt, 32)], 1)
    tiles = np.stack(planes, 1).reshape(nt, -1)
    per = SLOT // (kt * 1024 * len(planes) + 1024)
    self.chunks += [tiles[i:i + per].tobytes() + tail[i:i + per].tobytes() for i in range(0, nt, per)]
    self.add([len(planes)])

  def add(self, *values):
    for v in values:
      v = np.asarray(v, np.float32).reshape(-1)
      self.params.append(np.pad(v, (0, -len(v) % 32)))


def pack(magic, layers, stream, *extra):
  """Header: magic, sizes of the sections, number of chunks. Sections: layers, curves, parameters, extra, chunk sizes, chunks."""
  sizes = np.array([len(c) for c in stream.chunks], np.uint32)
  sections = [layers.tobytes(), curves().tobytes(), np.concatenate(stream.params).astype(np.float32).tobytes(), *extra]
  table = np.pad(sizes, (0, -len(sizes) % 32)).tobytes()
  header = np.zeros(32, np.uint32)
  values = [magic, *map(len, sections), len(sizes), len(table)]
  header[:len(values)] = values
  return b''.join([header.tobytes(), *sections, table, *stream.chunks])


# ***** driving model *****

# The matrices with 8-bit weights (quantize_policy.py): the transformers, the summarizers of the off and on policy, and the networks of the outputs.
# These keep 16 bits: the encoders of desire, traffic side and delays (few of their inputs are in recorded drives), the final layers and the summarizer
# of the point policy (0.6, 0.5 and 2.1 M weights that gave half of the 8-bit error), and the vision head.
EIGHT_BIT = r'((off_policy|on_policy)\.(?!.*(encoder|final_layer))|point_policy\.hydra\.head_mlp)'

# The ONNX exporter renamed and transposed some weights.
RENAMED = {f'{side}.temporal_summarizer.{name}': f'val_{value}' for side, values in (('off_policy', (254, 255, 258, 259, 273, 276)),
                                                                                     ('on_policy', (450, 451, 454, 455, 469, 472)))
           for name, value in zip(('mlp1.c_fc', 'mlp1.c_proj', 'mlp2.c_fc', 'mlp2.c_proj', 'desire_encoder.net.0', 'desire_encoder.net.2'), values, strict=True)}
RENAMED |= {f'{side}.temporal_summarizer.transformer.layers.{layer}.{name}': f'val_{value}'
            for side, layer, values in (('off_policy', 0, (314, 336, 340, 342)), ('off_policy', 1, (346, 365, 369, 371)), ('off_policy', 2, (375, 394, 398, 400)),
                                        ('off_policy', 3, (404, 423, 427, 429)), ('on_policy', 0, (507, 526, 530, 532)))
            for name, value in zip(('attention.c_attn', 'attention.c_proj', 'mlp.c_fc', 'mlp.c_proj'), values, strict=True)}


def driving_layers(layers):
  """Returns the order of the last channels."""
  e, channel, smooth, mean = 'vision.encoder.', layers.channel, layers.smooth, layers.mean
  layers.pointwise('stem0', e + 'stem.0.reparam_conv', np.full(24, 1 / 63.75 / 256), 127.5 * 256, smooth('stem0'), mean['pixels'])
  s, z, m = layers.gelu('stem0')
  layers.depthwise('stem1', e + 'stem.1.reparam_conv', s, z, smooth('stem1'), m)
  s, z, m = layers.gelu('stem1')
  layers.pointwise('stem2', e + 'stem.2.reparam_conv', s, z, smooth('stem2'), m)
  s, z, m = layers.gelu('stem2')
  for i, count in enumerate((2, 2, 6, 2)):
    if i:
      n = f'{e}stages.{i}.downsample.proj.'
      order = layers.depthwise(f's{i}.down', n + '0.reparam_conv', s, z, channel(f's{i}.down'), m)
      layers.pointwise(f's{i}.mix', n + '1.reparam_conv', layers.step[f's{i}.down'], 32768, smooth(f's{i}.mix'), mean[f's{i}.down'], order=order)
      s, z, m = layers.gelu(f's{i}.mix')
    for b in range(count):
      n, t = f'{e}stages.{i}.blocks.{b}.', f's{i}.b{b}.'
      residual = channel(t + 'skip', t + 'out')
      layers.depthwise(t + 'skip', n + 'token_mixer.reparam_conv', s, z, residual, m)
      layers.depthwise(t + 'wide', n + 'mlp.conv.conv', residual, 32768, channel(t + 'wide'), mean[t + 'skip'])
      layers.pointwise(t + 'fc1', n + 'mlp.fc1', layers.step[t + 'wide'], 32768, smooth(t + 'fc1'), mean[t + 'wide'])
      s, z, m = layers.gelu(t + 'fc1')
      layers.pointwise(t + 'out', n + 'mlp.fc2', s, z, residual, m, layers.w[n + 'layer_scale.gamma'].reshape(-1).astype(np.float64))
      s, z, m = residual, 32768, mean[t + 'out']
  return layers.depthwise('final', e + 'final_conv.reparam_conv', s, z, channel('final'), m)


def driving(w, calibration):
  floor = {'1': 8, '2': 4, '3': 4}
  layers = Layers(w, calibration, gelu_erf, 1.5, lambda name: 4 if name.startswith('final') else floor.get(name[1], 16) if name[0] == 's' else 16)
  if not (np.all(w['vision._mean'] == 127.5) and np.all(w['vision._std'] == 63.75)):
    raise ValueError('The driving model has another image scale')
  order = driving_layers(layers)
  stream, e = Stream(), 'vision.encoder.'

  def weight(name):
    return w[RENAMED[name]].T if name in RENAMED else w[name + '.weight']

  def matrix(*names):
    """One product for the outputs of all names. With 8-bit weights, the bias takes the mean error of the rounding."""
    rows = [weight(n) for n in names]
    bias = np.concatenate([w.get(n + '.bias', np.zeros(len(r), np.float32)) for n, r in zip(names, rows, strict=True)])
    q8 = None
    if all(re.match(EIGHT_BIT, n) for n in names) and 'q8.' + names[0] in calibration:        # calibrate.py has no 8-bit weights yet
      q8 = [np.concatenate([calibration[f'{k}.{n}'] for n in names]) for k in ('q8', 'step8')]
      bias = bias + np.concatenate([calibration[f'bias8.{n}'] for n in names])
    stream.matrix(np.concatenate(rows), bias, q8)

  def norm(name):
    stream.add(w[name + '.weight'], w[name + '.bias'])

  def mlp(name):
    norm(name + '.norm')
    matrix(name + '.c_fc')
    matrix(name + '.c_proj')

  def pair(name):
    a = weight(name + '.net.0')
    stream.add(a[:, 0], a[:, 1], w[name + '.net.0.bias'])
    matrix(name + '.net.2')

  def temporal(side, count, position):
    t = side + '.temporal_summarizer.'
    mlp(t + 'mlp1')
    mlp(t + 'mlp2')
    stream.add(w[position])
    matrix(t + 'desire_encoder.net.0')
    matrix(t + 'desire_encoder.net.2')
    pair(t + 'traffic_encoder')
    pair(t + 'action_t_encoder')
    for i in range(count):
      a = f'{t}transformer.layers.{i}.'
      norm(a + 'attention.norm')
      matrix(a + 'attention.c_attn')
      norm(a + 'attention.q_norm')
      norm(a + 'attention.k_norm')
      matrix(a + 'attention.c_proj')
      mlp(a + 'mlp')

  # The end of the vision network
  stream.add(layers.step['final'][order])
  fc1, fc2, head = (w[f'{e}{n}.weight'][:, :, 0, 0] for n in ('final_conv.se.fc1', 'final_conv.se.fc2', 'head.fc'))
  stream.matrix(fc1[:, order], w[e + 'final_conv.se.fc1.bias'])
  stream.matrix(fc2[order], w[e + 'final_conv.se.fc2.bias'][order])
  stream.matrix(head[:, order], w[e + 'head.fc.bias'])
  # The three policy networks
  q = 'point_policy.'
  mlp(q + 'summarizer.mlp1')
  mlp(q + 'summarizer.mlp2')
  matrix(*(q + 'hydra.final_layer.' + h for h in ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'wide_from_device_euler', 'road_transform')))
  mlp(q + 'hydra.head_mlp.pose')
  matrix(q + 'hydra.final_layer.pose')
  stream.add(w[q + 'hydra.scale_layer.pose.scale'])
  temporal('off_policy', 4, 'view_9')
  h = 'off_policy.temporal_hydra.'
  for n in ('plan', 'lead', 'lead_prob', 'action', 'desire_state'):
    mlp(f'{h}head_mlp.{n}')
    matrix(f'{h}final_layer.{n}')
    if n in ('plan', 'lead', 'action'):
      stream.add(w[f'{h}scale_layer.{n}.scale'])
  temporal('on_policy', 1, 'view_19')
  pair('on_policy.action_encoder')
  mlp('on_policy.residual_hydra.head_mlp.residual_action')
  matrix('on_policy.residual_hydra.final_layer.residual_action')

  def empty(side):
    """The history entry of a frame before the start: the summary of a zero feature"""
    x = np.zeros(512)
    for name in (f'{side}.temporal_summarizer.mlp1', f'{side}.temporal_summarizer.mlp2'):
      y = (x - x.mean()) / np.sqrt(x.var() + 1e-5) * w[name + '.norm.weight'].astype(np.float64) + w[name + '.norm.bias']
      y = weight(name + '.c_fc').astype(np.float64) @ y
      x = x + weight(name + '.c_proj').astype(np.float64) @ (np.maximum(y, 0) - gelu_tanh(np.abs(y)))
    return x.astype(np.float32).tobytes()

  return pack(0x314e5848, layers, stream, empty('off_policy') + empty('on_policy')), layers


# ***** driver monitoring model *****

def patch_order():
  """The first layer sees 12 x 12 pixels every 8 pixels. Columns: 2 groups of 8 pixels (the last 4 unused) x 12 rows x 8 pixels."""
  order = np.full(192, -1)
  for row in range(12):
    for col in range(12):
      order[col // 8 * 96 + row * 8 + col % 8] = (row % 4 * 4 + col % 4) * 9 + row // 4 * 3 + col // 4
  return order


def monitoring_layers(layers):
  w, n, mean = layers.w, '_vision._backbone.', layers.mean
  s, z, m = np.full(16, 1 / 255 / 256), 0, mean['pixels']          # a pixel is code pixel * 256, and zero is code 0
  for name, source in (('a0', 'conv_stem'), ('a1', 'blocks.0.0.conv'), ('a2', 'blocks.0.1.conv'), ('a3', 'blocks.1.0.conv'), ('a4', 'blocks.1.1.conv')):
    order, shape = None, w[f'{n}{source}.weight'].shape
    if name == 'a0':
      order = patch_order()
    elif shape[-1] == 3:
      layers.parts.append(halves(z))
      order = (np.arange(shape[1])[None] * 9 + np.arange(9)[:, None]).reshape(-1)      # the position in the filter first, then the channel
    layers.pointwise(name, n + source, s, z, layers.smooth(name), m, order=order)
    s, z, m = layers.gelu(name)
  for stage in (2, 3):
    out = layers.channel(*[f's{stage}.b{b}.out' for b in range(6)])    # all blocks of a stage add to the same tensor
    for b in range(6):
      t, source = f's{stage}.b{b}.', f'{n}blocks.{stage}.{b}.'
      if source + 'dw_start.conv.weight' in w:
        layers.depthwise(t + 'start', source + 'dw_start.conv', s, z, layers.channel(t + 'start'), m)
        s, z, m = layers.step[t + 'start'], 32768, mean[t + 'start']
      layers.pointwise(t + 'exp', source + 'pw_exp.conv', s, z, layers.smooth(t + 'exp'), m)
      s, z, m = layers.gelu(t + 'exp')
      if source + 'dw_mid.conv.weight' in w:
        layers.depthwise(t + 'mid', source + 'dw_mid.conv', s, z, layers.smooth(t + 'mid'), m)
        s, z, m = layers.gelu(t + 'mid')
      layers.pointwise(t + 'out', source + 'pw_proj.conv', s, z, out, m)
      s, z, m = out, 32768, mean[t + 'out']
  layers.pointwise('last', n + 'blocks.4.0.conv', s, z, layers.smooth('last'), m)
  layers.gelu('last')


def monitoring(w, calibration):
  layers, n = Layers(w, calibration, gelu_tanh, 1.5, lambda name: 32), '_vision._backbone.'
  monitoring_layers(layers)
  # Two layers, then the small output networks side by side as four layers
  stream = Stream()
  stream.add(layers.step['last'] / 2 / 96, layers.zero['last'], np.concatenate([w['unsqueeze'].reshape(-1), w['rsqrt'].reshape(-1)]))
  stream.matrix(w[n + 'conv_head.weight'][:, :, 0, 0], w[n + 'conv_head.weight_bias'])
  stream.matrix(w[n + 'classifier.weight'], w[n + 'classifier.bias'])
  heads = ('pose', 'faceprob', 'eyeprob', 'eyeclosed', 'phone', 'sleep')
  names = [f'_driver_predictor_{side}.heads.{h}' for side in ('lhd', 'rhd') for h in heads] + ['_summary_predictor']
  for i, layer in enumerate(('0.1', '1.0', '2.0', '3')):
    blocks = [(w[f'{x}.{layer}.weight'], w[f'{x}.{layer}.bias']) for x in names]
    full, row, col = np.zeros((sum(len(b) for _, b in blocks), sum(a.shape[1] for a, _ in blocks) if i else 515), np.float32), 0, 0
    for a, b in blocks:
      full[row:row + len(b), col:col + a.shape[1]] = a
      row, col = row + len(b), col + a.shape[1] if i else 0
    stream.matrix(full, np.concatenate([b for _, b in blocks]))
  return pack(0x314d4448, layers, stream), layers


def rename(weights, names):
  return {str(n): x.astype(np.float32) if x.dtype == np.float16 else x for n, x in zip(names, weights.values(), strict=True)}


def convert(name, source, calibration):
  """Returns the model file for the DSP, and its description."""
  source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
  if source_sha256 != str(calibration['source']):
    raise ValueError(f'There is no NPU conversion for this {source.name} ({source_sha256[:16]}). Make one: see "A new model" in {Path(__file__).parent}/README.md')
  if name == 'driving' and not any(k.startswith('q8.') for k in calibration):
    raise ValueError('The calibration file has no 8-bit weights for the policy: run quantize_policy.py')
  weights, _, _, metadata = read_onnx(source)
  model, _ = {'driving': driving, 'monitoring': monitoring}[name](rename(weights, calibration['names']), calibration)
  slices = pickle.loads(base64.b64decode(metadata['output_slices']))
  return model, {'source_sha256': source_sha256, 'model_sha256': hashlib.sha256(model).hexdigest(),
                 'output_slices': {k: [v.start, v.stop] for k, v in slices.items()}}


def publish(folder, pins, name, model, info, calibration=None):
  """Write a model file (and its calibration file) with its hash in the name, and its description to the pin file."""
  files = {'': (f'{name}-{info["model_sha256"][:12]}.bin', model)}
  if calibration is not None:
    files['calibration_'] = (f'{name}-calibration-{hashlib.sha256(calibration).hexdigest()[:12]}.npz', calibration)
  folder.mkdir(parents=True, exist_ok=True)
  entry = {'source_sha256': info['source_sha256']}
  for key, (file, data) in files.items():
    (folder / file).write_bytes(data)
    entry |= {key + 'url': URL + file, key + 'size': len(data), (key or 'model_') + 'sha256': hashlib.sha256(data).hexdigest()}
  entry['output_slices'] = info['output_slices']
  found = json.loads(pins.read_bytes()) if pins.is_file() else {}
  text = json.dumps({**found, name: entry}, indent=2)
  pins.write_text(re.sub(r'\[\s+(\d+),\s+(\d+)\s+\]', r'[\1, \2]', text) + '\n')
  print(f'{folder / files[""][0]}: {len(model) / 1e6:.1f} MB')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('name', choices=('driving', 'monitoring'))
  for argument in ('onnx', 'calibration', 'folder', 'pins'):
    parser.add_argument(argument, type=Path)
  args = parser.parse_args()
  with np.load(args.calibration) as data:
    try:
      model, info = convert(args.name, args.onnx, dict(data))
    except ValueError as error:
      parser.exit(1, f'{error}\n')
  publish(args.folder, args.pins, args.name, model, info, args.calibration.read_bytes())
