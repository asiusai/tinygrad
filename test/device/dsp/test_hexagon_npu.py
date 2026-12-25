# Tests for the Hexagon v68 DSP HCQ2 backend, pure-Python ELF32 linker, and extra.hexagon custom-kernel library.
# Offline linker/layout/cross-compile tests run on any host with Hexagon-capable clang; hardware tests run on Dragon Q6A (/dev/fastrpc-cdsp).
import os, struct, subprocess, sys, unittest
import numpy as np
from pathlib import Path
from tinygrad import Tensor, TinyJit, Context, dtypes
from tinygrad.uop.ops import UOp, KernelInfo
from tinygrad.runtime.ops_dsp import DSPCompiler, _extract_entry_symbol
from tinygrad.runtime.support.dsp_elf import link_hexagon_so, EM_HEXAGON
from tinygrad.runtime.support.dsp_runtime import DSP_RUNTIME_C, FLAG_NEED_HVX, FLAG_MULTI_HVX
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
    __attribute__((visibility("default")))
    void __tg_entry_test12345678(void *ctx, const uint64_t *args, int gid) {
      (void)ctx; (void)gid;
      HVX_Vector *out = (HVX_Vector *)(uintptr_t)args[0];
      const HVX_Vector *in = (const HVX_Vector *)(uintptr_t)args[1];
      out[0] = Q6_V_vxor_VV(in[0], in[0]);
    }
    """
    obj = comp._compile_obj(src, hvx=True)
    so = link_hexagon_so(obj)
    self.assertEqual(_extract_entry_symbol(so), ("__tg_entry_test12345678", FLAG_NEED_HVX))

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
    from extra.hexagon.ops import hmx_linear
    with Context(DEV="DSP::v68;CPU:CLANG:arm64,cortex-a78", ALLOW_DEVICE_USAGE=0):
      x = Tensor.empty(2, 64, dtype=dtypes.float, device="DSP")
      w_chunks = Tensor.empty(4096, dtype=dtypes.uint8, device="DSP")
      w_sizes = Tensor.empty(1, dtype=dtypes.uint32, device="DSP")
      y = (hmx_linear(x, w_chunks, w_sizes, 2, 64, 32, bits=16).relu() + 1.0)
      fn, _ = y.export()
      lin = compile_linear(create_linear(fn))
      self.assertEqual(len(lin.src), 1)
      progs = [u for u in lin.toposort() if u.op is Ops.PROGRAM]
      self.assertGreaterEqual(len(progs), 2)  # hmx_linear, fused relu+1, plus hcq_submit

  def test_pure_tinygrad_emits_hvx_vectors(self):
    from tinygrad.helpers import Context
    from tinygrad.codegen import create_linear
    from tinygrad.codegen.compile import compile_linear
    from tinygrad.uop.ops import Ops
    with Context(DEV="DSP::v68;CPU:CLANG:arm64,cortex-a78", ALLOW_DEVICE_USAGE=0):
      a = Tensor.empty(512, dtype=dtypes.float, device="DSP")
      b = Tensor.empty(512, dtype=dtypes.float, device="DSP")
      fn, _ = ((a * b + 1.0).relu()).export()
      lin = compile_linear(create_linear(fn))
      srcs = [u.src[2].arg for u in lin.toposort() if u.op is Ops.PROGRAM and u.device == "DSP"]
      self.assertTrue(any("float32" in s for s in srcs), f"expected 128-byte HVX float32 vector codegen, got {srcs}")

@unittest.skipUnless(HAS_DSP, "requires Hexagon CDSP (/dev/fastrpc-cdsp)")
class TestHexagonHardware(unittest.TestCase):
  def test_standard_ops_zero_custom_kernels(self):
    rng = np.random.default_rng(7)
    # 1. Float32 elementwise, pad, cat, where, bitcast, reductions, activations, matmul
    a_np = rng.standard_normal((16, 64)).astype(np.float32)
    b_np = rng.standard_normal((64, 32)).astype(np.float32)
    a, b = Tensor(a_np, device="DSP"), Tensor(b_np, device="DSP")
    y = (a @ b).layernorm().gelu().silu().sigmoid().softmax().numpy()
    ref = (Tensor(a_np, device="CPU") @ Tensor(b_np, device="CPU")).layernorm().gelu().silu().sigmoid().softmax().numpy()
    np.testing.assert_allclose(y, ref, atol=1e-4, rtol=1e-4)

    # 2. ReLU + pad + cat + where (HVX 128B vector paths)
    x_np = rng.standard_normal(512).astype(np.float32)
    w_np = rng.standard_normal(512).astype(np.float32)
    y_vec = Tensor.cat(Tensor(x_np, device="DSP").relu().pad(((0, 32),)), (Tensor(x_np, device="DSP") > 0).where(Tensor(w_np, device="DSP"), -1.0)).numpy()
    ref_vec = np.concatenate([np.pad(np.maximum(x_np, 0.0), (0, 32)), np.where(x_np > 0, w_np, -1.0)])
    np.testing.assert_allclose(y_vec, ref_vec, atol=1e-5, rtol=1e-5)

    # 3. Integer dtypes (int32, int16, uint8)
    for np_dt, tg_dt in ((np.int32, dtypes.int32), (np.int16, dtypes.int16), (np.uint8, dtypes.uint8)):
      u_np = rng.integers(0, 60, size=256, dtype=np_dt)
      v_np = rng.integers(1, 40, size=256, dtype=np_dt)
      got = (Tensor(u_np, dtype=tg_dt, device="DSP") + Tensor(v_np, dtype=tg_dt, device="DSP") * 2).numpy()
      np.testing.assert_array_equal(got, (u_np + v_np * np_dt(2)).astype(np_dt))

    # 4. Conv2d (standard + depthwise + stride)
    img_np = rng.standard_normal((1, 4, 16, 16)).astype(np.float32)
    k_np = rng.standard_normal((8, 4, 3, 3)).astype(np.float32)
    dw_np = rng.standard_normal((8, 1, 3, 3)).astype(np.float32)
    y_conv = Tensor(img_np, device="DSP").conv2d(Tensor(k_np, device="DSP"), stride=2, padding=1).relu().conv2d(
      Tensor(dw_np, device="DSP"), groups=8, padding=1).numpy()
    ref_conv = Tensor(img_np, device="CPU").conv2d(Tensor(k_np, device="CPU"), stride=2, padding=1).relu().conv2d(
      Tensor(dw_np, device="CPU"), groups=8, padding=1).numpy()
    np.testing.assert_allclose(y_conv, ref_conv, atol=1e-4, rtol=1e-4)

  def test_pure_tinygrad_mlp_cnn_jit(self):
    # End-to-end neural network on DSP with ZERO custom kernels inside @TinyJit.
    rng = np.random.default_rng(42)
    w_c1 = (rng.standard_normal((16, 3, 3, 3)) * 0.2).astype(np.float32)
    b_c1 = (rng.standard_normal(16) * 0.05).astype(np.float32)
    w_fc1 = (rng.standard_normal((16, 64)) * 0.2).astype(np.float32)
    b_fc1 = (rng.standard_normal(64) * 0.05).astype(np.float32)
    w_fc2 = (rng.standard_normal((64, 16)) * 0.2).astype(np.float32)
    b_fc2 = (rng.standard_normal(16) * 0.05).astype(np.float32)

    def make_net(dev:str):
      c1, cb1 = Tensor(w_c1, device=dev).realize(), Tensor(b_c1, device=dev).realize()
      f1, fb1 = Tensor(w_fc1, device=dev).realize(), Tensor(b_fc1, device=dev).realize()
      f2, fb2 = Tensor(w_fc2, device=dev).realize(), Tensor(b_fc2, device=dev).realize()
      def fwd(x:Tensor) -> Tensor:
        h = x.conv2d(c1, cb1, stride=2, padding=1).relu().mean(axis=(2, 3))
        h = h + ((h.layernorm() @ f1 + fb1).gelu() @ f2 + fb2)
        return h.softmax()
      return fwd

    dsp_jit = TinyJit(make_net("DSP"))
    cpu_fn = make_net("CPU")
    for k in range(3):
      x_np = rng.standard_normal((1, 3, 16, 16)).astype(np.float32)
      y_dsp = dsp_jit(Tensor(x_np, device="DSP").realize()).numpy()
      y_cpu = cpu_fn(Tensor(x_np, device="CPU")).numpy()
      np.testing.assert_allclose(y_dsp, y_cpu, atol=1e-4, rtol=1e-4)

  def test_parallel_grid_dispatch(self):
    def par_add(C:UOp, A:UOp, B:UOp) -> UOp:
      g = UOp.special(8, "gidx0")
      i = UOp.range(128, 0)
      idx = g * 128 + i
      return C[idx].store(A[idx] + B[idx] * 2.0).end(i).sink(arg=KernelInfo(name="par_add_8x128", opts_to_apply=()))
    a_np = np.arange(1024, dtype=np.float32)
    b_np = np.arange(1024, dtype=np.float32) * 0.5
    out = Tensor.custom_kernel(Tensor.empty(1024, dtype=dtypes.float, device="DSP"),
                               Tensor(a_np, device="DSP"), Tensor(b_np, device="DSP"), fxn=par_add)[0].numpy()
    np.testing.assert_allclose(out, a_np + b_np * 2.0, atol=1e-5)

  def test_hmx_linear(self):
    from extra.hexagon import HMXLinear
    rng = np.random.default_rng(11)
    w1 = rng.standard_normal((128, 128)).astype(np.float32) * 0.1
    b1 = rng.standard_normal(128).astype(np.float32) * 0.05
    x_np = rng.standard_normal((4, 128)).astype(np.float32)

    lin16 = HMXLinear(w1, b1, bits=16, device="DSP")
    lin8 = HMXLinear(w1, b1, bits=8, device="DSP")
    x = Tensor(x_np, device="DSP").realize()

    y16 = lin16(x).numpy()
    ref = x_np @ w1.T + b1
    self.assertLess(np.linalg.norm(y16 - ref) / np.linalg.norm(ref), 1e-3)

    y8 = lin8(x).numpy()
    self.assertLess(np.linalg.norm(y8 - ref) / np.linalg.norm(ref), 2e-2)

  def test_multiprocess_cdsp_sharing(self):
    code = (
      "import numpy as np; from tinygrad import Tensor; "
      "x = Tensor(np.arange(512, dtype=np.float32), device='DSP'); "
      "y = ((x * 2.0 + 1.0).relu().layernorm()).numpy(); "
      "assert np.all(np.isfinite(y)) and abs(float(y.mean())) < 1e-4"
    )
    procs = [subprocess.Popen([sys.executable, "-c", code]) for _ in range(2)]
    rcs = [p.wait(timeout=30) for p in procs]
    self.assertEqual(rcs, [0, 0])

  def test_jit_save_load(self):
    import tempfile
    from tinygrad.engine.jit import jit_save, jit_load
    state = Tensor.zeros(256, dtype=dtypes.float, device="DSP").realize()
    w = Tensor(np.arange(256, dtype=np.float32) * 0.5, device="DSP").realize()
    x = Tensor(np.ones(256, dtype=np.float32), device="DSP").realize()
    step = TinyJit(lambda v: (state.assign(state + v + w) + 0).realize())
    reset = TinyJit(lambda: state.assign(Tensor.zeros(256, dtype=dtypes.float, device="DSP")).realize())
    for _ in range(3):
      reset()
      step(x)
    with tempfile.TemporaryDirectory() as td:
      fn = os.path.join(td, "dsp_jit.safetensors")
      jit_save({"step": step, "reset": reset}, fn)
      loaded = jit_load(fn)
      loaded["reset"]()
      out1 = loaded["step"](x).numpy().copy()
      out2 = loaded["step"](x).numpy().copy()
      np.testing.assert_allclose(out1, 1.0 + np.arange(256, dtype=np.float32) * 0.5, atol=1e-5)
      np.testing.assert_allclose(out2, 2.0 * (1.0 + np.arange(256, dtype=np.float32) * 0.5), atol=1e-5)

  def test_compile_and_load_monitoring_safetensors(self):
    weights = Path("/data/openpilot/openpilot/selfdrive/npu/models/monitoring.safetensors")
    if not weights.is_file(): self.skipTest("monitoring.safetensors not present")
    import tempfile
    from examples.openpilot.compile_dsp import compile_dsp
    with tempfile.TemporaryDirectory() as td:
      with Context(DEV="DSP"):
        compile_dsp("monitoring", str(weights), os.path.join(td, "monitoring_tinygrad.safetensors"), benchmark_runs=1)
        compile_dsp("monitoring", str(weights), os.path.join(td, "monitoring_rt.safetensors"), benchmark_runs=1, retargetable=True)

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
