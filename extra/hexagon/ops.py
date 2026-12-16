# Reusable Hexagon v68 custom kernels written in tinygrad Tensor.custom_kernel syntax.
from __future__ import annotations
import re
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.uop.ops import UOp, KernelInfo
from extra.hexagon.primitives import HVX_FLOAT_C, HMX_F32_C
from extra.hexagon.layout import pack_linear_f32

def dsp_kernel(name:str, body:str, toplevel:str="", multi_hvx:bool=False):
  """Create a Tensor.custom_kernel fxn for Hexagon v68.
  In `body`, use $0, $1, ... to reference buffer pointers or scalar Variable args (no brace escaping needed)."""
  fmt_body = re.sub(r"\$(\d+)", r"{\1}", body.replace("{", "{{").replace("}", "}}"))
  def _fxn(*args:UOp) -> UOp:
    nodes: list[UOp] = []
    if toplevel: nodes.append(UOp.native("/*DSP_TOPLEVEL*/\n" + toplevel, fmt=True).call())
    if multi_hvx: nodes.append(UOp.native("/*DSP_MULTI_HVX*/", fmt=True).call())
    call_args = [a if a.addrspace == AddrSpace.ALU else a.index(*([0] * max(1, len(a.shape)))) for a in args]
    nodes.append(UOp.native(fmt_body, fmt=True).call(*call_args))
    return UOp.sink(*nodes, arg=KernelInfo(name=name))
  return _fxn

# ***** Standalone Float32 Hexagon v68 Custom Kernels *****

def hmx_linear(x:Tensor, w_chunks:Tensor, w_sizes:Tensor, rows:int, inputs:int, outputs:int, bits:int=16) -> Tensor:
  """HMX float32 linear layer: out[rows, outputs] = x[rows, inputs] @ W^T + bias.
  Uses 16-bit (3-store) or 8-bit (2-store) HMX matmul with non-coherent 1<<29 user DMA into VTCM."""
  assert inputs % 64 == 0 and outputs % 32 == 0 and 1 <= rows <= 32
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
  def __init__(self, weight:np.ndarray, bias:np.ndarray|None=None, bits:int=16, device:str="DSP"):
    self.out_features, self.in_features = weight.shape
    blob, sizes, self.pad_in, self.pad_out = pack_linear_f32(weight, bias, bits=bits)
    self.bits = bits
    self.w_chunks = Tensor(blob, device=device).realize()
    self.w_sizes = Tensor(sizes, device=device).realize()

  def __call__(self, x:Tensor) -> Tensor:
    orig_ndim = x.ndim
    if orig_ndim == 1: x2 = x.reshape(1, -1)
    else: x2 = x
    rows, k = int(x2.shape[0]), int(x2.shape[1])
    if k < self.pad_in: x2 = x2.pad(((0, 0), (0, self.pad_in - k))).contiguous()
    y = hmx_linear(x2, self.w_chunks, self.w_sizes, rows, self.pad_in, self.pad_out, bits=self.bits)
    if self.pad_out != self.out_features: y = y[:, :self.out_features]
    return y.reshape(self.out_features) if orig_ndim == 1 else y

def hvx_layernorm(x:Tensor, weight_bias:Tensor, eps:float=1e-5) -> Tensor:
  """HVX float32 LayerNorm over last dim (multiple of 32). weight_bias holds [gamma (D), beta (D)] float32."""
  d = int(x.shape[-1])
  assert d % 32 == 0
  rows = int(x.numel() // d)
  n_vecs = d // 32
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"hvx_layernorm_{rows}x{d}",
    toplevel=HVX_FLOAT_C,
    body=f"hvx_layernorm_buf((const V *)$1, (V *)$0, {rows}, {n_vecs}, (const V *)$2, {eps:.9e}f);",
  )
  return Tensor.custom_kernel(out, x, weight_bias, fxn=fxn)[0]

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

def hvx_sigmoid(x:Tensor, curve:Tensor) -> Tensor:
  """HVX float32 Sigmoid using 64-segment quadratic vlut16 table."""
  n = int(x.numel())
  assert n % 32 == 0
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"hvx_sigmoid_{n}",
    toplevel=HVX_FLOAT_C,
    body=f"hvx_sigmoid_buf((const V *)$1, (V *)$0, {n // 32}, (const V *)$2);",
  )
  return Tensor.custom_kernel(out, x, curve, fxn=fxn)[0]

def hvx_relu(x:Tensor) -> Tensor:
  """HVX float32 ReLU (vectorized 32-wide vmux)."""
  n = int(x.numel())
  assert n % 32 == 0
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"hvx_relu_{n}",
    toplevel=HVX_FLOAT_C,
    body=f"for (int i = 0; i < {n // 32}; i++) ((V *)$0)[i] = POSITIVE_V(((const V *)$1)[i]);",
  )
  return Tensor.custom_kernel(out, x, fxn=fxn)[0]
