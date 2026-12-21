# Reusable Hexagon v68 custom kernels written in tinygrad Tensor.custom_kernel syntax.
from __future__ import annotations
import re
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import UOp, KernelInfo
from tinygrad.runtime.ops_dsp import DSPNative
from extra.hexagon.primitives import HVX_FLOAT_C, HMX_F32_C
from extra.hexagon.layout import pack_linear_f32, pack_matrix_f32, chunk_size, assemble

def dsp_kernel(name:str, body:str, toplevel:str="", multi_hvx:bool=False):
  """Create a Tensor.custom_kernel fxn for Hexagon v68.
  In `body`, use $0, $1, ... to reference buffer pointers or scalar Variable args (no brace escaping needed)."""
  fmt_body = re.sub(r"\$(\d+)", r"{\1}", body.replace("{", "{{").replace("}", "}}"))
  native = DSPNative(fmt_body, toplevel, multi_hvx)
  def _fxn(*args:UOp) -> UOp:
    call_args = [a if a.addrspace == AddrSpace.ALU else a.index(*([0] * max(1, len(a.shape)))) for a in args]
    return UOp.sink(UOp.native(native, fmt=True).call(*call_args), arg=KernelInfo(name=name))
  return _fxn

# ***** Standalone Float32 Hexagon v68 Custom Kernels *****

def hmx_linear(x:Tensor, w_chunks:Tensor, w_sizes:Tensor, rows:int, inputs:int, outputs:int, bits:int=16) -> Tensor:
  """HMX float32 linear layer: out[rows, outputs] = x[rows, inputs] @ W^T + bias.
  Uses 16-bit (3-store) or 8-bit (2-store) HMX matmul with non-coherent 1<<29 user DMA into VTCM."""
  assert inputs % 64 == 0 and outputs % 32 == 0 and rows >= 1
  planes = 2 if bits == 16 else 1
  n_chunks = int(w_sizes.shape[0])
  out = Tensor.empty(rows, outputs, dtype=dtypes.float, device=x.device) if x.ndim == 2 else Tensor.empty(outputs, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"hmx_linear_{rows}x{inputs}x{outputs}_b{bits}",
    toplevel=HMX_F32_C,
    body=f"hmx_linear_f32_run(dsp_ctx, $1, $0, $2, $3, {n_chunks}, {rows}, {inputs}, {outputs}, {planes});",
  )
  return Tensor.custom_kernel(out, x, w_chunks, w_sizes, fxn=fxn)[0]

class HMXLinear:
  """Drop-in tinygrad module wrapping a float32 weight matrix + bias for Hexagon HMX execution."""
  def __init__(self, weight:np.ndarray|None=None, bias:np.ndarray|None=None, bits:int=16, device:str="DSP"):
    if weight is not None:
      self.out_features, self.in_features = weight.shape
      blob, sizes, self.pad_in, self.pad_out = pack_linear_f32(weight, bias, bits=bits)
      self.bits = bits
      self.w_chunks = Tensor(blob, device=device).realize()
      self.w_sizes = Tensor(sizes, device=device).realize()

  @classmethod
  def from_quant(cls, q:np.ndarray, step:np.ndarray, bias:np.ndarray|None=None, device:str="DSP", slot:int=512 << 10) -> "HMXLinear":
    obj = cls(None)
    out_f, in_f = q.shape
    pad_in, pad_out = (-in_f) % 64, (-out_f) % 32
    qp = np.pad(q, ((0, pad_out), (0, pad_in))) if (pad_in or pad_out) else q
    sp = np.pad(np.asarray(step, np.float32), (0, pad_out), constant_values=np.float32(1e-12 / 32639)) if pad_out else np.asarray(step, np.float32)
    bp = np.zeros(out_f + pad_out, np.float32) if bias is None else np.pad(np.asarray(bias, np.float32), (0, pad_out))
    chunks, _ = pack_matrix_f32({"weight": qp, "step": sp, "bias": bp}, slot=slot, planes_param=False)
    obj.out_features, obj.in_features = out_f, in_f
    obj.pad_in, obj.pad_out = in_f + pad_in, out_f + pad_out
    obj.bits = 16 if q.dtype == np.int16 else 8
    obj.w_chunks = Tensor(assemble([p for c in chunks for p in c]), device=device).realize()
    obj.w_sizes = Tensor(np.array([chunk_size(c) for c in chunks], dtype=np.uint32), device=device).realize()
    return obj

  @classmethod
  def from_packed(cls, out_f:int, in_f:int, pad_in:int, pad_out:int, bits:int, w_chunks:Tensor, w_sizes:Tensor) -> "HMXLinear":
    obj = cls(None)
    obj.out_features, obj.in_features = out_f, in_f
    obj.pad_in, obj.pad_out, obj.bits = pad_in, pad_out, bits
    obj.w_chunks, obj.w_sizes = w_chunks, w_sizes
    return obj

  def __call__(self, x:Tensor) -> Tensor:
    orig_ndim = x.ndim
    if orig_ndim == 1: x2 = x.reshape(1, -1)
    else: x2 = x
    rows, k = int(x2.shape[0]), int(x2.shape[1])
    if k < self.pad_in: x2 = x2.pad(((0, 0), (0, self.pad_in - k))).contiguous()
    y = hmx_linear(x2, self.w_chunks, self.w_sizes, rows, self.pad_in, self.pad_out, bits=self.bits)
    if self.pad_out != self.out_features: y = y[:, :self.out_features]
    return y.reshape(self.out_features) if orig_ndim == 1 else y

def hvx_rectify(x:Tensor, curve:Tensor, name:str="hvx_rectify") -> Tensor:
  """HVX float32 smooth activation (GeLU / SiLU) using 64-segment quadratic vlut16 table."""
  n = int(x.numel())
  assert n % 32 == 0
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"{name}_{n}",
    toplevel=HVX_FLOAT_C,
    body=f"hvx_rectify_buf((const V *)$1, (V *)$0, {n // 32}, (const V *)$2);",
  )
  return Tensor.custom_kernel(out, x, curve, fxn=fxn)[0]
