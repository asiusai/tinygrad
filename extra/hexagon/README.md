# Hexagon v68 NPU backend (`DSP`) and custom kernels

Tinygrad runs natively on QCS6490 / Dragon Q6A Hexagon v68 CDSP through `/dev/fastrpc-cdsp` and `/dev/dma_heap/system` with HCQ2 single-FastRPC command batching, 2 MiB VTCM, HMX, and 2x HVX workers.

## Standard tinygrad usage

```python
from tinygrad import Tensor, TinyJit

x = Tensor.randn(16, 128, device="DSP")
y = (x @ x.T).layernorm().gelu().softmax().numpy()
```

Environment variables:

- `DSP_SHELL`: path to `fastrpc_shell_unsigned_3` (auto-detected on Dragon Q6A).
- `DSP_CC` / `DSP_LD`: override Hexagon `clang` / `ld.lld` (uses the pure-Python ELF32 linker in `tinygrad/runtime/support/dsp_elf.py` when `ld.lld` is absent).
- `DSP_PYELF=1`: force the pure-Python Hexagon ELF32 linker.
- `DEV="DSP::v68" ALLOW_DEVICE_USAGE=0`: cross-compile kernels on a PC without DSP hardware.

## Custom kernels (`extra.hexagon`)

Use `dsp_kernel` to write Hexagon v68 custom kernels in `Tensor.custom_kernel` syntax with `$0, $1, ...` argument placeholders and optional `multi_hvx=True` (2-worker HVX thread pool + main-thread HMX/DMA):

```python
from extra.hexagon import HMXLinear, hvx_layernorm, hvx_relu, dsp_kernel

lin = HMXLinear(weight_f32, bias_f32, bits=16, device="DSP")
y = hvx_relu(lin(x))
```

## Openpilot NPU models (`extra.hexagon.models`)

- `DriverMonitoring(weights_path)`: loads `monitoring.safetensors`, runs the 16-bit VTCM Conv/Inverted-Bottleneck backbone + streamed float32 HMX head in one HCQ2 batch.
- `BigDriving(weights_path)`: loads `big.safetensors`, runs the ConvNeXt-XL (3, 3, 27, 3) vision backbone + dual 4-layer causal Temporal Transformers (with `prepare_next()` inter-frame KV cache precomputation) + single-precision policy heads in one HCQ2 batch.

```python
from tinygrad import Tensor
from extra.hexagon.models import BigDriving

model = BigDriving("path/to/big.safetensors")
model.reset()
out = model(pixels_u8_tensor, controls_f32_tensor)  # -> float32[2066]
model.prepare_next()  # optional inter-frame KV precomputation
```

## Tests

```sh
# Offline linker & layout tests (any host with Hexagon-capable clang):
python3 -m unittest test.device.dsp.test_hexagon_npu -v

# On Dragon Q6A (/dev/fastrpc-cdsp present), the same command runs all hardware tests too.
```
