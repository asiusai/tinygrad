# Tests for the Hexagon v68 DSP HCQ2 backend, pure-Python ELF32 linker, and extra.hexagon custom-kernel library.
# Offline linker/layout/cross-compile tests run on any host with Hexagon-capable clang; hardware tests run on Dragon Q6A (/dev/fastrpc-cdsp).
import os, struct, unittest
import numpy as np
from pathlib import Path
from tinygrad import Tensor, TinyJit, dtypes
from tinygrad.runtime.ops_dsp import DSPCompiler, _extract_entry_symbol
from tinygrad.runtime.support.dsp_elf import link_hexagon_so, EM_HEXAGON
from tinygrad.runtime.support.dsp_runtime import DSP_RUNTIME_C
from extra.hexagon.layout import pack_linear_f32, WeightArena

HAS_DSP = Path("/dev/fastrpc-cdsp").exists() and not os.getenv("MOCKDSP")

class TestHexagonOffline(unittest.TestCase):
  def test_dsp_elf_linker_runtime(self):
    comp = DSPCompiler(arch="v68")
    obj = comp._compile_obj(DSP_RUNTIME_C, hvx=False)
    so = link_hexagon_so(obj)
    self.assertEqual(so[:4], b"\x7fELF")
    e_type, e_machine = struct.unpack_from("<HH", so, 16)
    self.assertEqual(e_type, 3)  # ET_DYN
    self.assertEqual(e_machine, EM_HEXAGON)
    self.assertIn(b"tg_dsp_invoke\0", so)
    self.assertIn(b"HAP_power_set\0", so)

  def test_dsp_elf_linker_hvx_kernel(self):
    comp = DSPCompiler(arch="v68")
    src = """
    #include <stdint.h>
    #include <hexagon_types.h>
    #include <hvx_hexagon_protos.h>
    void __tg_entry_test12345678(void *ctx, const uint64_t *args) {
      (void)ctx;
      HVX_Vector *out = (HVX_Vector *)(uintptr_t)args[0];
      const HVX_Vector *in = (const HVX_Vector *)(uintptr_t)args[1];
      out[0] = Q6_V_vxor_VV(in[0], in[0]);
    }
    """
    obj = comp._compile_obj(src, hvx=True)
    so = link_hexagon_so(obj)
    self.assertEqual(_extract_entry_symbol(so), "__tg_entry_test12345678")

  def test_layout_pack_linear_f32(self):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((50, 100)).astype(np.float32)
    b = rng.standard_normal(50).astype(np.float32)
    for bits in (8, 16):
      blob, sizes, pad_in, pad_out = pack_linear_f32(w, b, bits=bits)
      self.assertEqual(pad_in, 128)
      self.assertEqual(pad_out, 64)
      self.assertEqual(int(sizes.sum()), len(blob))
      self.assertGreater(len(sizes), 0)

  def test_weight_arena_alignment(self):
    ar = WeightArena()
    o0 = ar.add(np.zeros(13, dtype=np.uint8))
    o1 = ar.add(np.ones(257, dtype=np.uint8))
    self.assertEqual(o0, 0)
    self.assertEqual(o1, 128)
    buf = ar.to_numpy()
    self.assertEqual(len(buf), 128 + 384)
    self.assertTrue(np.all(buf[128:128 + 257] == 1))

  def test_cross_compile_export(self):
    from tinygrad.helpers import Context
    from tinygrad.codegen import create_linear
    from tinygrad.codegen.compile import compile_linear
    from tinygrad.uop.ops import Ops
    from extra.hexagon.ops import hmx_linear, hvx_relu
    with Context(DEV="DSP::v68", HCQ_RUNTIME_DEV="CPU:CLANG:arm64,cortex-a78", ALLOW_DEVICE_USAGE=0):
      x = Tensor.empty(2, 64, dtype=dtypes.float, device="DSP")
      w_chunks = Tensor.empty(4096, dtype=dtypes.uint8, device="DSP")
      w_sizes = Tensor.empty(1, dtype=dtypes.uint32, device="DSP")
      y = (hvx_relu(hmx_linear(x, w_chunks, w_sizes, 2, 64, 32, bits=16)) + 1.0)
      fn, _ = y.export()
      lin = compile_linear(create_linear(fn))
      self.assertEqual(len(lin.src), 1)
      progs = [u for u in lin.toposort() if u.op is Ops.PROGRAM]
      self.assertGreaterEqual(len(progs), 3)  # hmx_linear, hvx_relu, elementwise +1, plus hcq_submit

@unittest.skipUnless(HAS_DSP, "requires Hexagon CDSP (/dev/fastrpc-cdsp)")
class TestHexagonHardware(unittest.TestCase):
  def test_standard_ops(self):
    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((16, 32)).astype(np.float32)
    b_np = rng.standard_normal((32, 24)).astype(np.float32)
    a, b = Tensor(a_np, device="DSP"), Tensor(b_np, device="DSP")
    y = (a @ b).layernorm().gelu().softmax().numpy()
    ref = (Tensor(a_np, device="CPU") @ Tensor(b_np, device="CPU")).layernorm().gelu().softmax().numpy()
    np.testing.assert_allclose(y, ref, atol=1e-5, rtol=1e-5)

    x_np = rng.standard_normal((1, 4, 8, 8)).astype(np.float32)
    w_np = rng.standard_normal((6, 4, 3, 3)).astype(np.float32)
    y_conv = Tensor(x_np, device="DSP").conv2d(Tensor(w_np, device="DSP"), padding=1).numpy()
    ref_conv = Tensor(x_np, device="CPU").conv2d(Tensor(w_np, device="CPU"), padding=1).numpy()
    np.testing.assert_allclose(y_conv, ref_conv, atol=1e-5, rtol=1e-5)

  def test_hmx_linear_and_hvx_primitives(self):
    from extra.hexagon import HMXLinear, hvx_layernorm, hvx_relu
    rng = np.random.default_rng(11)
    w1 = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    b1 = rng.standard_normal(128).astype(np.float32) * 0.05
    x_np = rng.standard_normal((4, 128)).astype(np.float32)

    lin16 = HMXLinear(w1, b1, bits=16, device="DSP")
    lin8 = HMXLinear(w1, b1, bits=8, device="DSP")
    x = Tensor(x_np, device="DSP").realize()

    y16 = lin16(x).numpy()
    ref = x_np @ w1.T + b1
    rel16 = np.linalg.norm(y16 - ref) / np.linalg.norm(ref)
    self.assertLess(rel16, 1e-3)

    y8 = lin8(x).numpy()
    rel8 = np.linalg.norm(y8 - ref) / np.linalg.norm(ref)
    self.assertLess(rel8, 2e-2)

    ln_w = rng.standard_normal(128).astype(np.float32)
    ln_b = rng.standard_normal(128).astype(np.float32)
    ln_p = Tensor(np.concatenate([ln_w, ln_b]), device="DSP").realize()
    y_ln = hvx_relu(hvx_layernorm(x, ln_p)).numpy()
    mean = x_np.mean(axis=-1, keepdims=True)
    var = ((x_np - mean) ** 2).mean(axis=-1, keepdims=True)
    ref_ln = np.maximum((x_np - mean) / np.sqrt(var + 1e-5) * ln_w + ln_b, 0.0)
    np.testing.assert_allclose(y_ln, ref_ln, atol=1e-4, rtol=1e-4)

  def test_mixed_tinyjit_multi_hvx(self):
    from extra.hexagon import dsp_kernel
    add_worker_c = """
    static void add_one_worker(const DspJob *j, int worker, int i) {
      (void)worker;
      float *dst = (float *)j->z;
      const float *src = (const float *)j->x;
      dst[i] = src[i] + 1.0f;
    }
    """
    fxn = dsp_kernel(
      "test_multi_hvx_add1",
      toplevel=add_worker_c,
      multi_hvx=True,
      body="DspJob j = {0}; j.z = $0; j.x = $1; dsp_ctx->finish(dsp_ctx->post(add_one_worker, &j, 64, 0, 0, 0, -1));",
    )
    @TinyJit
    def step(x:Tensor) -> Tensor:
      y = (x * 2.0).contiguous()
      z = Tensor.custom_kernel(Tensor.empty(64, dtype=dtypes.float, device="DSP"), y, fxn=fxn)[0]
      return z + 3.0

    for k in range(4):
      x_np = np.arange(64, dtype=np.float32) + k
      out = step(Tensor(x_np, device="DSP").realize()).numpy()
      np.testing.assert_allclose(out, x_np * 2.0 + 4.0, atol=1e-5)

  def test_large_buffer_and_lru_coherency(self):
    # Tests >256 KiB output (_copyout on-demand flush) and LRU input buffer reuse (pending_inv ring).
    rng = np.random.default_rng(99)
    for k in range(4):
      x_np = rng.standard_normal(131072).astype(np.float32)  # 512 KiB (> 256 KiB inline flush threshold)
      y = (Tensor(x_np, device="DSP") * 1.5 + float(k)).numpy()
      np.testing.assert_allclose(y, x_np * 1.5 + float(k), atol=1e-5)

if __name__ == "__main__":
  unittest.main()
