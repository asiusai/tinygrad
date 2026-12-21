# Memory layout of the Big Driving ("Impala") model for the Hexagon v68 kernels in big_ops.py.
# big.safetensors has the quantized values of each layer in natural order. BigLayout puts them in the order of the DSP program:
# parameter blocks (as the C structs read them), weight chunks for the DMA stream, and the table of chunks for one frame.
from __future__ import annotations
import numpy as np
from extra.hexagon.layout import fields, halves, split_i16, chunk_size, pack_big_pieces, pack_big_depthwise, pack_narrow_f32, pack_matrix_f32

BIG_FORMAT = "2"
BIG_SLOT = 66 << 10  # the memory slot of the output networks
BLOCKS = [(s, b) for s, depth in enumerate((3, 3, 27, 3)) for b in range(depth)]
BANDS = (16, 4, 1, 1)  # the DSP reads the matrices of a stage again for each band of rows
SIDES = ("off_policy", "on_policy")
ENCODERS = ("desire_encoder", "traffic_encoder", "action_t_encoder")
# output networks in DSP order: (8-bit MLP, its 16-bit final layers, its output scale)
_P, _OFF, _ON = "point_policy.hydra.", "off_policy.temporal_hydra.", "on_policy.temporal_hydra."
HEADS = [
  ("point_policy.summarizer.mlp1", (), None),
  ("point_policy.summarizer.mlp2", tuple(_P + "final_layer." + k for k in ("lane_lines", "lane_lines_prob", "road_edges", "meta", "desire_pred",
                                                                         "wide_from_device_euler", "road_transform")), None),
  (_P + "head_mlp.pose", (_P + "final_layer.pose",), _P + "scale_layer.pose"),
  (_OFF + "head_mlp.plan", (_OFF + "final_layer.plan",), _OFF + "scale_layer.plan"),
  (_OFF + "head_mlp.lead", (_OFF + "final_layer.lead",), _OFF + "scale_layer.lead"),
  (_OFF + "head_mlp.lead_prob", (_OFF + "final_layer.lead_prob",), None),
  (_OFF + "head_mlp.desire_state", (_OFF + "final_layer.desire_state",), None),
  (_ON + "head_mlp.action", (_ON + "final_layer.action",), _ON + "scale_layer.action"),
]
OFF_ACTION_HEAD = (_OFF + "head_mlp.action", (_OFF + "final_layer.action",), _OFF + "scale_layer.action")

def lut_vector(values) -> np.ndarray:
  """64 halfwords in vlut16 order: entry e is in word (e & 15) + 16 * (e >> 4 & 1), half e >> 5."""
  v, e = np.zeros((32, 2), np.int16), np.arange(64)
  v[(e & 15) + 16 * (e >> 4 & 1), e >> 5] = values
  return v.reshape(-1)

def pad32(v) -> np.ndarray:
  v = np.asarray(v, np.float32).reshape(-1)
  return np.pad(v, (0, -len(v) % 32))

class BigLayout:
  """params: parameter blocks (128-byte aligned). chunks: weight chunks of the DMA stream. table: (offset, size) of the chunks of one frame,
  then of prepare_next. offsets: starts of the off_policy and on_policy parameters, and of the floating-point parameters."""
  def __init__(self, ts:dict[str, np.ndarray]):
    self.ts = ts
    self.params: list[bytes] = []
    self.chunks: list = []
    self.poff: dict[str, int] = {}
    self.params_size, self.chunks_size = 0, 0
    self.run: list[tuple[int, int]] = []
    self.prep: list[tuple[int, int]] = []
    self._vision()
    self._policy()
    self.table = np.array(self.run + self.prep, np.uint32).reshape(-1, 2)

  # ***** blocks *****

  def param(self, name:str, *xs) -> None:
    for i, x in enumerate(xs):
      key = name if len(xs) == 1 else f"{name}.{i}"
      b = x if isinstance(x, bytes) else np.ascontiguousarray(x).tobytes()
      self.poff[key] = self.params_size
      self.params.append(b + bytes(-len(b) % 128))
      self.params_size += len(b) + (-len(b) % 128)

  def stream(self, made:list, repeat:int=1, slot:int|None=None) -> None:
    first = len(self.run)
    for c in made:
      assert slot is None or chunk_size(c) <= slot
      self.run.append((self.chunks_size, chunk_size(c)))
      self.chunks_size += chunk_size(c)
      self.chunks += list(c)
    self.run += self.run[first:] * (repeat - 1)

  def matrix(self, name:str, order:np.ndarray|None=None, repeat:int=1) -> None:
    """A matrix product. order: the input of each column. A wide matrix has twice the inputs: the codes, then the codes / 256."""
    t = fields(self.ts, name)
    q = t["weight"]
    if q.dtype == np.int16:  # two passes: the tiles of the high and the low bytes in turn
      assert order is None
      high, low = split_i16(q.astype(np.int64))
      t = {"weight_high": high.astype(np.int8), "weight_low": low.astype(np.int8), "exponent": t["exponent"], "mantissa": t["mantissa"],
           "bias": t["bias"], "bias_low": t["bias_low"]}
    elif order is not None:
      k = len(order)
      q = np.concatenate([q[:, order]] + ([q[:, k + order]] if q.shape[1] == 2 * k else []), 1)
      t = {**t, "weight": q}
    self.stream(pack_big_pieces(t), repeat)

  def norm(self, name:str) -> None:
    t = fields(self.ts, name)
    h = np.zeros(32, np.float32)
    h[:4], h[5] = (1 / len(t["offset_weight"]), t["eps"], t["gain"], t["offset"]), t["center"]
    h = h.view(np.int32)
    h[4] = t["shift"]
    self.param(name, h, np.stack([halves(t["stat_weight"]), halves(t["offset_weight"])], 1))

  def gelu(self, name:str) -> None:
    """For each tile of 32 channels: shift, limit and size, then the vectors of the scales and of the codes for 0"""
    t = fields(self.ts, name)
    head = np.zeros((len(t["scale"]) // 32, 32), np.int32)
    head[:, 0], head[:, 1], head[:, 2] = t["shift"], t["limit"], t["size"]
    self.param(name, np.concatenate([head.view(np.uint16), halves(t["scale"]), halves(t["zero"].astype(np.int64) + 32768)], 1))

  def curve(self, name:str) -> np.ndarray:
    """The table of a floating-point activation: the segments, then the range and the unit"""
    last = np.zeros(32, np.float32)
    last[:2] = self.ts[name + ".range"]
    return np.concatenate([np.concatenate([lut_vector(r) for r in self.ts[name + ".table"]]).view(np.float32), last])

  # ***** network *****

  def _vision(self) -> None:
    ts = self.ts
    self.param("gelu_tables", np.stack([lut_vector(r) for r in ts["gelu_tables"]]))
    self.norm("stem.1")
    self.param("stem.x", np.stack([halves(np.minimum(ts["stem.x.gain"], 32767)), halves(ts["stem.x.bias"])], 1))
    stem_order = [(2 * k + i // 4) * 16 + i % 4 * 4 + x for k in range(12) for i in (0, 4, 2, 6, 1, 5, 3, 7) for x in range(4)]
    self.matrix("stem.0", np.array(stem_order), 16)
    for s, b in BLOCKS:
      if b == 0 and s:
        channels = 128 << s
        self.norm(f"stages.{s}.downsample.0")
        self.matrix(f"stages.{s}.downsample.1", np.array([c * 4 + k for k in range(4) for c in range(channels)]), 4 if s == 1 else 1)
      t = f"stages.{s}.blocks.{b}."
      self.gelu(t + "gelu")
      self.norm(t + "norm")
      self.param(t + "conv_dw", pack_big_depthwise(fields(ts, t + "conv_dw")))
      first = len(self.run)
      self.matrix(t + "mlp.fc1")
      self.matrix(t + "mlp.fc2")
      self.run += self.run[first:] * (BANDS[s] - 1)
    self.norm("head.norm")
    self.matrix("head.fc")

  def _mlp(self, name:str) -> None:
    self.norm(name + ".norm")
    self.gelu(name + ".gelu")
    self.matrix(name + ".fc")
    self.matrix(name + ".proj")

  def _policy(self) -> None:
    ts = self.ts
    self.offsets = []
    for side in SIDES:
      self.offsets.append(self.params_size)
      t = side + ".temporal_summarizer."
      self._mlp(t + "mlp1")
      self._mlp(t + "mlp2")
      self.param(t + "scale", halves(ts[t + "scale"]))
      # frame, channel tile, site pair, channel, site
      self.param(t + "position", ts[t + "pos"].reshape(9, 16, 2, 16, 32).transpose(0, 3, 1, 4, 2).astype(np.int16))
      for i in range(4):
        name = f"{t}transformer.layers.{i}.attention"
        self.norm(name + ".norm")
        h = np.zeros(32, np.int32)
        h[:4] = [ts[f"{name}.{k}"] for k in ("score_exponent", "score_mantissa", "score_bias", "softmax_shift")]
        self.param(name + ".header", h)
        for key in ("q_norm", "k_norm"):
          q = fields(ts, f"{name}.{key}")
          h = np.zeros(32, np.float32)
          h[:2] = q["eps"], q["gain"]
          h = h.view(np.int32)
          h[2] = q["shift"]
          self.param(f"{name}.{key}", h, halves(q["stat_weight"]), halves(q["bias"]))
        k = len(self.run)
        self.matrix(name + ".attn")
        parts = len(self.run) - k
        self.matrix(name + ".proj")
        self._mlp(f"{t}transformer.layers.{i}.mlp")
        # prepare_next makes the keys and values of old frames. The last layer needs only those, not its queries.
        self.prep += self.run[k:] if i < 3 else self.run[k + parts // 3 : k + parts]
    self.offsets.append(self.params_size)

    self.param("attention_positions", np.repeat(ts["softmax_exp"].astype(np.int16)[:, None], 64, 1))
    self.gelu_curve = self.curve("curves.gelu_tanh")
    self.param("curves", self.gelu_curve, self.curve("curves.silu"))
    for side in SIDES: self.param(side + ".temporal_summarizer.history_start", halves(ts[side + ".temporal_summarizer.history_start"]))
    self.param("steps", ts["feature_step"], *(ts[side + ".temporal_summarizer.step"] for side in SIDES))
    for side in SIDES:
      t = side + ".temporal_summarizer."
      self.param(t + "inverse_step", (1 / ts[t + "step"].astype(np.float64)).astype(np.float32))
      for k in ENCODERS: self.param(t + k, ts[f"{t}{k}.net.0.weight"].T, ts[f"{t}{k}.net.0.bias"], ts[f"{t}{k}.net.2.weight"].T)

    # output networks: their floating-point parameters are one block, their weights come after all other weights
    self.has_off_action = _OFF + "final_layer.action.weight" in ts
    heads = HEADS + ([OFF_ACTION_HEAD] if self.has_off_action else [])
    floats, later = [], []
    for net, finals, scale in heads:
      floats += [pad32(ts[net + ".norm.weight"]), pad32(ts[net + ".norm.bias"]), pad32(ts[net + ".c_proj.input_scale"])]
      later += [pack_narrow_f32(fields(ts, f"{net}.{k}"), BIG_SLOT) for k in ("c_fc", "c_proj")]
      if finals: later.append(pack_matrix_f32(self._finals(finals), BIG_SLOT, planes_param=False)[0])
      if scale is not None: floats.append(pad32(ts[scale + ".scale"]))
    self.output_networks = np.concatenate(floats)
    self.param("output_networks", self.output_networks)
    for made in later: self.stream(made, slot=BIG_SLOT)

  def _finals(self, names:tuple[str, ...]) -> dict[str, np.ndarray]:
    """16-bit output layers side by side, rows padded to 32"""
    q, step, bias = (np.concatenate([self.ts[f"{n}.{k}"] for n in names]) for k in ("weight", "step", "bias"))
    rows, columns = q.shape
    assert columns % 64 == 0
    pad = -rows % 32
    return {"weight": np.pad(q, ((0, pad), (0, 0))), "step": np.pad(step, (0, pad), constant_values=np.float32(1e-12 / 32639)),
            "bias": np.pad(bias, (0, pad))}
