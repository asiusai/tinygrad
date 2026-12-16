from __future__ import annotations
import ctypes, os, mmap, tempfile, pathlib, threading, contextlib, subprocess, struct, fcntl, signal, shutil, time, hashlib
from dataclasses import dataclass
from tinygrad.device import BufferStorage, MMIOInterface, BufferSpec, Compiled, Allocator, Program, HCQ_RUNTIME_DEV
from tinygrad.renderer import Compiler, TinyELF
from tinygrad.dtype import dtypes, AddrSpace
from tinygrad.uop.ops import Ops, UOp, UPat, PatternMatcher, KernelInfo, uopfunc
from tinygrad.helpers import getenv, round_up, mv_address, to_mv, cpu_objdump, system, DEBUG, suppress_finalizing, Target, unwrap, to_name, diskcache
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.engine.realize import get_call_kernel_args
from tinygrad.runtime.support.hcq2 import HWQueue, unwrap_view, pack_args, patch, make_program
from tinygrad.runtime.support.dsp_elf import link_hexagon_so
from tinygrad.runtime.support.dsp_runtime import (
  DSP_LD, DSP_CTX_HEADER, DSP_RUNTIME_C,
  CMD_EXEC, CMD_SIGNAL, CMD_TIMESTAMP, CMD_WAIT, CMD_MEM_BARRIER,
  FLAG_NEED_HVX, FLAG_MULTI_HVX,
  RT_CLOSE, RT_INIT_ENGINE, RT_LOAD_KERNEL, RT_UNLOAD_KERNEL, RT_RUN_BATCH, RT_FLUSH_RANGE,
)
if getenv("IOCTL"): import extra.dsp.run # noqa: F401 # pylint: disable=unused-import

# Mainline Linux FastRPC & DMA-BUF ioctls (/usr/include/misc/fastrpc.h)
def _iowr(nr:int, size:int) -> int: return (3 << 30) | (size << 16) | (ord("R") << 8) | nr

class FastrpcInvokeArg(ctypes.Structure):
  _fields_ = [("ptr", ctypes.c_uint64), ("length", ctypes.c_uint64), ("fd", ctypes.c_int32), ("attr", ctypes.c_uint32)]

class FastrpcInvoke(ctypes.Structure):
  _fields_ = [("handle", ctypes.c_uint32), ("sc", ctypes.c_uint32), ("args", ctypes.c_uint64)]

class FastrpcInitCreate(ctypes.Structure):
  _fields_ = [("filelen", ctypes.c_uint32), ("filefd", ctypes.c_int32), ("attrs", ctypes.c_uint32), ("siglen", ctypes.c_uint32),
              ("file", ctypes.c_uint64)]

class FastrpcReqMmap(ctypes.Structure):
  _fields_ = [("fd", ctypes.c_int32), ("flags", ctypes.c_uint32), ("vaddrin", ctypes.c_uint64), ("size", ctypes.c_uint64),
              ("vaddrout", ctypes.c_uint64)]

class FastrpcMemMap(ctypes.Structure):
  _fields_ = [("version", ctypes.c_int32), ("fd", ctypes.c_int32), ("offset", ctypes.c_int32), ("flags", ctypes.c_uint32),
              ("vaddrin", ctypes.c_uint64), ("length", ctypes.c_uint64), ("vaddrout", ctypes.c_uint64),
              ("attrs", ctypes.c_int32), ("reserved", ctypes.c_int32 * 4)]

class FastrpcMemUnmap(ctypes.Structure):
  _fields_ = [("version", ctypes.c_int32), ("fd", ctypes.c_int32), ("vaddr", ctypes.c_uint64), ("length", ctypes.c_uint64),
              ("reserved", ctypes.c_int32 * 5)]

FASTRPC_IOCTL_INVOKE = _iowr(3, ctypes.sizeof(FastrpcInvoke))
FASTRPC_IOCTL_INIT_CREATE = _iowr(5, ctypes.sizeof(FastrpcInitCreate))
FASTRPC_IOCTL_MMAP = _iowr(6, ctypes.sizeof(FastrpcReqMmap))
FASTRPC_IOCTL_MUNMAP = _iowr(7, 16)
FASTRPC_IOCTL_MEM_MAP = _iowr(10, ctypes.sizeof(FastrpcMemMap))
FASTRPC_IOCTL_MEM_UNMAP = _iowr(11, ctypes.sizeof(FastrpcMemUnmap))
DMA_HEAP_IOCTL_ALLOC = 0xc0184800

FASTRPC_MODE_UNSIGNED_MODULE = 1 << 3
FASTRPC_MAP_FD = 2
LOADER, LISTENER, PROCESS = 0, 3, 4
LOADER_OPEN, LOADER_CLOSE, LISTENER_INIT, LISTENER_NEXT, PROCESS_EXIT = 0, 1, 3, 4, 2
FILES_HANDLE, MEMORY_HANDLE = 0x101, 0x102
LISTENER_MSG_SIZE = 1 << 16

@contextlib.contextmanager
def _block_signals():
  """Linux FastRPC cannot safely resume an interrupted ioctl without leaking DSP session memory."""
  prev = signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())
  try: yield
  finally: signal.pthread_sigmask(signal.SIG_SETMASK, prev)

def _find_tool(env_name:str, candidates:tuple[str, ...]) -> str|None:
  if (override:=getenv(env_name, "")): return override
  for name in candidates:
    if shutil.which(name): return name
  return None

def _find_shell() -> pathlib.Path:
  candidates = [
    *([] if not (s:=getenv("DSP_SHELL", "")) else [s]),
    "/data/openpilot/openpilot/selfdrive/npu/models/fastrpc_shell_unsigned_3",
    "/usr/lib/vamos/fastrpc_shell_unsigned_3",
    "/lib/firmware/fastrpc_shell_unsigned_3",
    "/dsp/cdsp/fastrpc_shell_unsigned_3",
    "/dsp/cdsp/fastrpc_shell_3",
  ]
  for p in candidates:
    if (path:=pathlib.Path(p)).is_file(): return path
  raise RuntimeError(f"fastrpc_shell_unsigned_3 not found (set DSP_SHELL); checked {candidates}")

# ***** Compiler & Renderer *****

class DSPCompiler(Compiler):
  def __init__(self, arch:str="v68", mock:bool=False):
    self.arch, self.mock = arch or "v68", mock
    self.cc = _find_tool("DSP_CC", ("clang-18", "clang-20", "clang-22", "clang")) or "clang"
    self.lld = None if mock else _find_tool("DSP_LD", ("ld.lld-18", "ld.lld-20", "ld.lld-22", "ld.lld"))
    super().__init__(None if mock else f"compile_dsp_{self.arch}_{'lld' if self.lld else 'pyelf'}")

  def _compile_obj(self, src:str, hvx:bool=True) -> bytes:
    hvx_flags = f"-mhvx={self.arch} -mhvx-length=128b" if hvx else ""
    with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as f:
      system(f"{self.cc} --target=hexagon -mcpu=hexagon{self.arch} {hvx_flags} -O3 -fno-builtin -ffreestanding "
             f"-fno-stack-protector -fPIC -Wno-unused-function -x c -c - -o {f.name}", input=src.encode())
      return pathlib.Path(f.name).read_bytes()

  def _link_so(self, obj:bytes) -> bytes:
    if self.lld is None or getenv("DSP_PYELF"): return link_hexagon_so(obj)
    with tempfile.NamedTemporaryFile(suffix=".o", delete=True) as fo, \
         tempfile.NamedTemporaryFile(suffix=".ld", delete=True) as fld, \
         tempfile.NamedTemporaryFile(suffix=".so", delete=True) as fso:
      fo.write(obj); fo.flush()
      fld.write(DSP_LD.encode()); fld.flush()
      system(f"{self.lld} -shared --hash-style=sysv -T {fld.name} {fo.name} -o {fso.name}")
      return pathlib.Path(fso.name).read_bytes()

  def compile(self, src:str) -> bytes:
    if self.mock:
      with tempfile.NamedTemporaryFile(delete=True) as f:
        system(f"{self.cc} -static --target=hexagon -mcpu=hexagon{self.arch} -fuse-ld=lld -nostdlib -mhvx={self.arch} -mhvx-length=128b "
               f"-O2 -Wall -Werror -fno-stack-protector -x c -fPIC -ffreestanding - -o {f.name}", input=src.encode())
        return pathlib.Path(f.name).read_bytes()
    return self._link_so(self._compile_obj(src, hvx=True))

  @diskcache
  def compile_runtime(self, src:str=DSP_RUNTIME_C) -> bytes:
    # Compiled WITHOUT -mhvx so Clang never emits HVX instructions in control/dispatcher code.
    return self._link_so(self._compile_obj(src, hvx=False))

  def disassemble(self, lib:bytes): return cpu_objdump(lib, "llvm-objdump")

def _is_dsp_toplevel(u:UOp) -> bool:
  return u.op is Ops.CALL and u.body.op is Ops.NATIVE and u.body.arg.fmt and isinstance(u.body.arg.code, str) and \
    u.body.arg.code.startswith("/*DSP_TOPLEVEL*/")

def _is_dsp_multi_hvx(u:UOp) -> bool:
  return u.op is Ops.CALL and u.body.op is Ops.NATIVE and u.body.arg.fmt and u.body.arg.code == "/*DSP_MULTI_HVX*/"

class DSPRenderer(ClangRenderer):
  # Do NOT set align_value(128) on arbitrary global buffers: Hexagon vmem silently masks addr & ~127 if sub-allocated < 128B.
  buffer_suffix = " restrict"
  kernel_typedef = "__attribute__((noinline)) void"
  extra_args = ["DspCtx *dsp_ctx"]
  packed_args = False
  type_map = { **ClangRenderer.type_map, dtypes.uint64: "unsigned long long", dtypes.int64: "long long" }
  code_for_op = {k:v for k,v in ClangRenderer.code_for_op.items() if k != Ops.SQRT}

  string_rewrite = PatternMatcher([
    (UPat(Ops.CALL, src=(UPat(Ops.NATIVE, name="f"),), allow_any_len=True, name="x"), lambda ctx,x,f:
     "" if f.arg.fmt and isinstance(f.arg.code, str) and (f.arg.code.startswith("/*DSP_TOPLEVEL*/") or f.arg.code == "/*DSP_MULTI_HVX*/") else None),
  ]) + ClangRenderer.string_rewrite

  def __init__(self, target:Target):
    self.target = target
    self.compiler = DSPCompiler(arch=target.arch or "v68")

  def render_vector_prefix(self, dt, count:int) -> str:
    # Hexagon scalar memd/HVX vmem fault or mask bits on unaligned addresses; element alignment keeps coalesced strided loads safe.
    vec = self._render_dtype(dt, count, AddrSpace.REG)
    return f"typedef {self.render_dtype(dt)} {vec} __attribute__((aligned({dt.itemsize}),ext_vector_type({count})));"

  def _render_defines(self, uops) -> list[str]:
    has_native = any(u.op is Ops.NATIVE or (u.op is Ops.CALL and u.body.op is Ops.NATIVE) for u in uops)
    defs = [DSP_CTX_HEADER]
    if has_native: defs += ["#include <hexagon_types.h>", "#include <hvx_hexagon_protos.h>"]
    defs += super()._render_defines(uops)
    # Hoist top-level C helper definitions (e.g., 2xHVX worker functions) emitted by custom kernels
    seen: set[str] = set()
    for u in uops:
      if _is_dsp_toplevel(u) and u.body.arg.code not in seen:
        seen.add(u.body.arg.code)
        defs.append(u.body.arg.code)
    return defs

  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    multi_hvx = any(_is_dsp_multi_hvx(u) for u in uops)
    defines = "\n".join(self._render_defines(uops))
    saved_typedef = self.kernel_typedef
    if multi_hvx: self.kernel_typedef = '__attribute__((noinline, target("no-hvx"))) void'
    try: body = self._render_body(function_name, kernel, bufs, uops, prefix)
    finally: self.kernel_typedef = saved_typedef
    marker = "/*DSP_MULTI_HVX*/\n" if multi_hvx else ""
    entry_sym = f"__tg_entry_{hashlib.sha256((marker + defines + body).encode()).hexdigest()[:12]}"
    entry = self._render_entry_for(function_name, entry_sym, bufs, multi_hvx)
    return marker + defines + "\n" + body + "\n" + entry

  def _render_entry_for(self, function_name:str, entry_sym:str, bufs:list[tuple[str,tuple[UOp,bool]]], multi_hvx:bool) -> str:
    attr = ' __attribute__((target("no-hvx")))' if multi_hvx else ""
    call_args = []
    for i, (_, (u, mutable)) in enumerate(bufs):
      if u.addrspace == AddrSpace.GLOBAL:
        dt = self._render_dtype(u.dtype, addrspace=u.addrspace, mutable=mutable, override_ptr=True)
        call_args.append(f"({dt})(uintptr_t)args[{i}]")
      else:
        dt = self._render_dtype(u.dtype)
        call_args.append(f"*(const {dt} *)(const void *)&args[{i}]")
    call_args.append("dsp_ctx")
    return f"void{attr} {entry_sym}(DspCtx *dsp_ctx, const uint64_t *args) {{\n  {function_name}({', '.join(call_args)});\n}}"

  def supported_dtypes(self): return {d for d in super().supported_dtypes() if d not in dtypes.fp8s+(dtypes.bfloat16,)}

# ***** HCQ2 Command Queue & Native Submitter *****

@uopfunc
def dsp_submit(req:UOp, ret:UOp, fd:UOp) -> UOp:
  # Block signals around FASTRPC_IOCTL_INVOKE so Ctrl+C cannot abort the ioctl mid-flight.
  all_set = UOp.placeholder((16,), dtypes.u64, addrspace=AddrSpace.REG)
  old_set = UOp.placeholder((16,), dtypes.u64, addrspace=AddrSpace.REG)
  s0 = UOp.native("sigfillset", dtype=dtypes.i32).call(all_set.index(0))
  s1 = UOp.native("pthread_sigmask", dtype=dtypes.i32).call(UOp.const(0, dtypes.i32), all_set.after(s0).index(0), old_set.index(0))
  r0 = UOp.native("ioctl", dtype=dtypes.i32).call(fd, UOp.const(FASTRPC_IOCTL_INVOKE, dtypes.u32), req.after(s1).index(0))
  s2 = UOp.native("pthread_sigmask", dtype=dtypes.i32).call(UOp.const(2, dtypes.i32), old_set.after(r0).index(0), UOp.const(0, dtypes.u64))
  return ret.after(s2).index(0).store(r0).sink()

class DSPComputeQueue(HWQueue):
  def memory_barrier(self): self.q(CMD_MEM_BARRIER, 0)
  def exec_barrier(self): pass  # DSP executes cmdbuf sequentially
  def signal(self, sig:UOp, val:UOp): self.q(CMD_SIGNAL, 0, sig.getaddr(self.devs), val.cast(dtypes.u64))
  def timestamp(self, sig:UOp): self.q(CMD_TIMESTAMP, 0, sig.getaddr(self.devs) + UOp.const(8, dtypes.u64))
  def wait(self, sig:UOp, val:UOp): self.q(CMD_WAIT, 0, sig.getaddr(self.devs), val.cast(dtypes.u64))

  def exec(self, call:UOp, prg:UOp):
    kargs = get_call_kernel_args(call, prg, self.devs)
    rows = [(i * 8, a) for i, a in enumerate(kargs)]
    args_lin = UOp(Ops.LINEAR, src=tuple(pack_args(rows, max(8, len(kargs) * 8))), arg="kernargs")
    src_str = prg.src[2].arg if len(prg.src) > 2 and isinstance(prg.src[2].arg, str) else ""
    flags = FLAG_MULTI_HVX if src_str.startswith("/*DSP_MULTI_HVX*/") else FLAG_NEED_HVX
    p = make_program(prg, 8, self.devs[0])
    self.q(CMD_EXEC, flags, p.after(p.store(prg)).getaddr(self.devs), args_lin.getaddr(self.devs))

  def submit(self, cmdbuf:UOp) -> UOp:
    ib, ib_off = unwrap_view(cmdbuf)
    host_dev = HCQ_RUNTIME_DEV.device
    fd = UOp.variable(to_name(self.devs[0], "fd"), 0, 2**31 - 1, dtypes.i32)
    rt = UOp.variable(to_name(self.devs[0], "rt_handle"), 0, 2**32 - 1, dtypes.u32)
    payload = patch(UOp.alloc((16,), dtypes.u8, device=host_dev, name="dsp_batch_in"),
                    [(0, ib.getaddr(self.devs) + ib_off), (8, UOp.const(cmdbuf.max_numel(), dtypes.u64))], bytes(16))
    arg = patch(UOp.alloc((24,), dtypes.u8, device=host_dev, name="dsp_invoke_arg"),
                [(0, payload.getaddr(host_dev)), (8, UOp.const(16, dtypes.u64)), (16, UOp.const(-1, dtypes.i32))], bytes(24))
    req = patch(UOp.alloc((16,), dtypes.u8, device=host_dev, name="dsp_invoke_req"),
                [(0, rt), (4, UOp.const((RT_RUN_BATCH << 24) | (1 << 16), dtypes.u32)), (8, arg.getaddr(host_dev))], bytes(16))
    return dsp_submit(req.after(cmdbuf, payload, arg), UOp.alloc((1,), dtypes.i32, device=host_dev, name="submit_ret"), fd)

if not getenv("MOCKDSP"):
  Compiled.pm_encode += PatternMatcher([
    (UPat.sink(arg=KernelInfo("dsp_compute_submit")).call(UPat()).after(allow_any_len=True, name="s"), lambda s: DSPComputeQueue(s).encode()),
  ])

# ***** Allocator & Mainline FastRPC Session *****

@dataclass
class DSPAllocMeta:
  fd: int
  cpu_map: mmap.mmap
  cpu_addr: int
  alloc_size: int
  dsp_va: int

def _alloc_dma_heap(size:int) -> tuple[int, mmap.mmap, int, int]:
  alloc_size = round_up(max(size, 1), mmap.PAGESIZE)
  with open("/dev/dma_heap/system", "r+b", buffering=0) as heap:
    req = bytearray(struct.pack("=QIIQ", alloc_size, 0, os.O_RDWR | os.O_CLOEXEC, 0))
    fcntl.ioctl(heap, DMA_HEAP_IOCTL_ALLOC, req, True)
  fd = struct.unpack("=QIIQ", req)[1]
  try:
    m = mmap.mmap(fd, alloc_size)
    addr = ctypes.addressof(ctypes.c_char.from_buffer(m))
  except BaseException:
    os.close(fd)
    raise
  return fd, m, addr, alloc_size

class DSPAllocator(Allocator['DSPDevice']):
  def _alloc(self, size:int, options:BufferSpec) -> BufferStorage:
    if getenv("MOCKDSP"):
      from tinygrad.runtime.autogen import libc
      va = libc.mmap(0, max(size, 1), mmap.PROT_READ|mmap.PROT_WRITE, mmap.MAP_SHARED|mmap.MAP_ANONYMOUS, -1, 0)
      return BufferStorage(DSPBuffer(va, size), None, MMIOInterface(va, size))
    fd, cpu_map, cpu_addr, alloc_size = _alloc_dma_heap(size)
    mm = FastrpcMemMap(version=0, fd=fd, offset=0, flags=FASTRPC_MAP_FD, vaddrin=0, length=alloc_size, vaddrout=0, attrs=0)
    try:
      with _block_signals():
        fcntl.ioctl(self.dev.rpc_fd, FASTRPC_IOCTL_MEM_MAP, mm, True)
    except BaseException:
      cpu_map.close()
      os.close(fd)
      raise
    meta = DSPAllocMeta(fd, cpu_map, cpu_addr, alloc_size, mm.vaddrout)
    return BufferStorage(mm.vaddrout, meta, MMIOInterface(cpu_addr, size, fmt="B"))

  @suppress_finalizing
  def _free(self, storage:BufferStorage, options:BufferSpec):
    if getenv("MOCKDSP"):
      from tinygrad.runtime.autogen import libc
      libc.munmap(storage.buf.va_addr, storage.buf.size)
      return
    meta: DSPAllocMeta = storage.meta
    if self.dev.rpc_fd >= 0:
      self.dev.synchronize()
      with contextlib.suppress(OSError), _block_signals():
        fcntl.ioctl(self.dev.rpc_fd, FASTRPC_IOCTL_MEM_UNMAP,
                    FastrpcMemUnmap(version=0, fd=meta.fd, vaddr=meta.dsp_va, length=meta.alloc_size), True)
    with contextlib.suppress(BufferError, ValueError): meta.cpu_map.close()
    if meta.fd >= 0:
      with contextlib.suppress(OSError): os.close(meta.fd)

  def _offset(self, buf, size:int, offset:int):
    if getenv("MOCKDSP"): return DSPBuffer(buf.va_addr + offset, size)
    return buf + offset

def _extract_entry_symbol(elf:bytes) -> str:
  # Find the exported __tg_entry_* symbol from the Hexagon ELF32 .so dynamic string table.
  idx = elf.find(b"__tg_entry_")
  if idx < 0: raise RuntimeError("DSP ELF missing __tg_entry_* symbol")
  end = elf.index(0, idx)
  return elf[idx:end].decode()

class DSPDevice(Compiled):
  renderers = [DSPRenderer]
  timestamp_divider = 1.0  # HAP_perf_get_time_us() returns microseconds

  def __init__(self, device:str=""):
    if getenv("MOCKDSP"):
      self.renderers = [MockDSPRenderer]
      super().__init__(device, DSPAllocator(self), MockDSPProgram)
      return

    self.rpc_fd: int = -1
    self._shell_fd: int = -1
    self._shell_map: mmap.mmap | None = None
    self._files: dict[int, tuple[bytes, int]] = {}
    self._images: dict[str, bytes] = {}
    self._listener: threading.Thread | None = None
    self._loaded_kernels: dict[bytes, tuple[int, int]] = {}  # lib_bytes -> (dl_handle, fn_ptr)
    self._lock = threading.Lock()
    self.rt_handle: int = 0
    self.vtcm_va: int = 0
    self.vtcm_size: int = 0

    self._open_session()
    super().__init__(device, DSPAllocator(self), None, arch="v68", props={"copy": 0})
    self.var_vals = {to_name(self.device, "fd"): self.rpc_fd, to_name(self.device, "rt_handle"): self.rt_handle}
    Compiled.pm_link += PatternMatcher([(UPat(Ops.ALLOC, name="p").store(UPat(Ops.PROGRAM, name="prg")), lambda p, prg, d=self:
      p.store(UOp(Ops.BINARY, arg=struct.pack("<Q", d.load_kernel(prg.src[3].arg)))) if p.device == d.device else None)])

  def _open_session(self):
    shell = _find_shell().read_bytes()
    self.rpc_fd = os.open("/dev/fastrpc-cdsp", os.O_RDWR | os.O_CLOEXEC)
    try:
      self._shell_fd, self._shell_map, shell_addr, _ = _alloc_dma_heap(len(shell))
      self._shell_map[:len(shell)] = shell
      with _block_signals():
        req = FastrpcInitCreate(filelen=len(shell), filefd=self._shell_fd, attrs=FASTRPC_MODE_UNSIGNED_MODULE, siglen=0, file=shell_addr)
        fcntl.ioctl(self.rpc_fd, FASTRPC_IOCTL_INIT_CREATE, req, True)
        self._rpc_invoke(LISTENER, LISTENER_INIT)
      self._listener = threading.Thread(target=self._listen, daemon=True)
      self._listener.start()

      # Compile (or fetch from diskcache) and load resident dsp_runtime.so
      rt_so = DSPCompiler(arch="v68").compile_runtime()
      self._images["tg_dsp_runtime.so"] = rt_so
      uri = b"file:///tg_dsp_runtime.so?tg_dsp_invoke&_modver=1.0&_dom=cdsp\0"
      res, err = bytearray(8), bytearray(255)
      self._rpc_invoke(LOADER, LOADER_OPEN, [bytearray(struct.pack("II", len(uri), len(err))), bytearray(uri)], [res, err])
      rt_h, status = struct.unpack("Ii", res)
      if status != 0: raise RuntimeError(f"DSP cannot load runtime: {status:#x} {err.split(bytes(1))[0].decode(errors='replace')}")
      self.rt_handle = rt_h

      # Power up HVX, HMX, DCVS v3 TURBO_PLUS, and acquire 2 MiB VTCM
      out_init = bytearray(24)
      self._rpc_invoke(self.rt_handle, RT_INIT_ENGINE, [bytearray(struct.pack("<I", 2 << 20))], [out_init])
      self.vtcm_va, self.vtcm_size, rc = struct.unpack("<QQq", out_init)
      if rc != 0: raise RuntimeError(f"DSP INIT_ENGINE failed: rc={rc}")
    except BaseException:
      self._close_session()
      raise

  def _rpc_invoke(self, handle:int, method:int, ins=(), outs=()):
    args = (FastrpcInvokeArg * max(1, len(ins) + len(outs)))()
    # Keep buffer references alive across ioctl
    bufs = []
    for a, v in zip(args, [*ins, *outs]):
      mv = memoryview(v)
      bufs.append(mv)
      a.ptr, a.length, a.fd, a.attr = mv_address(mv) if mv.nbytes else 0, mv.nbytes, -1, 0
    sc = (method << 24) | (len(ins) << 16) | (len(outs) << 8)
    req = FastrpcInvoke(handle=handle, sc=sc, args=ctypes.addressof(args))
    with _block_signals():
      st = fcntl.ioctl(self.rpc_fd, FASTRPC_IOCTL_INVOKE, req, True)
    if st: raise OSError(f"DSP method {handle:#x}.{method} returned {st:#x}")

  def _serve(self, handle:int, method:int, ins:list[bytes]) -> list[bytes]:
    if (handle, method) == (0, 0):
      return [struct.pack("Ii", {b"apps_std": FILES_HANDLE, b"apps_mem": MEMORY_HANDLE}[ins[1].split(b"\0")[0]], 0), b""]
    if (handle, method) == (0, 1): return [bytes(4), b""]
    if (handle, method) == (FILES_HANDLE, 19):
      fname = ins[3].split(b"\0")[0].decode()
      f = max(self._files, default=100) + 1
      self._files[f] = (self._images[fname], 0)
      return [struct.pack("I", f)]
    if (handle, method) == (FILES_HANDLE, 3):
      del self._files[struct.unpack_from("I", ins[0])[0]]
      return []
    if (handle, method) == (FILES_HANDLE, 4):
      f, sz = struct.unpack_from("II", ins[0])
      img, at = self._files[f]
      d = img[at:at + sz]
      self._files[f] = (img, at + len(d))
      return [struct.pack("II", len(d), len(d) < sz), d]
    if (handle, method) == (FILES_HANDLE, 9):
      f, off, orig = struct.unpack_from("IiI", ins[0])
      img, at = self._files[f]
      self._files[f] = (img, off + (0, at, len(img))[orig])
      return []
    if (handle, method) == (FILES_HANDLE, 10):
      return [struct.pack("Q", len(self._files[struct.unpack_from("I", ins[0])[0]][0]))]
    if (handle, method) == (MEMORY_HANDLE, 2):
      _, _, flags, _, _, sz = struct.unpack_from("iIIIQq", ins[0])
      req = FastrpcReqMmap(fd=-1, flags=flags, vaddrin=0, size=sz, vaddrout=0)
      fcntl.ioctl(self.rpc_fd, FASTRPC_IOCTL_MMAP, req, True)
      return [struct.pack("QQ", 0, req.vaddrout)]
    if (handle, method) == (MEMORY_HANDLE, 3):
      fcntl.ioctl(self.rpc_fd, FASTRPC_IOCTL_MUNMAP, bytearray(ins[0][:16]), True)
      return []
    raise NotImplementedError(f"unhandled DSP listener call {handle:#x}.{method}")

  def _listen(self):
    ctx, st, reply = 0, 0xffffffff, b""
    hdr, msg = bytearray(16), bytearray(LISTENER_MSG_SIZE)
    while True:
      req = bytearray(struct.pack("4I", ctx, st, len(reply), len(msg)))
      try: self._rpc_invoke(LISTENER, LISTENER_NEXT, [req, bytearray(reply)], [hdr, msg])
      except OSError: return
      ctx, h, sc, _ = struct.unpack("4I", hdr)
      ins, sizes, at = [], [], 0
      for _ in range((sc >> 16) & 255):
        sz, = struct.unpack_from("I", msg, at)
        start = (at + 4 + 7) & ~7
        ins.append(bytes(msg[start:start + sz]))
        at = start + sz
      for _ in range((sc >> 8) & 255):
        sizes.append(struct.unpack_from("I", msg, at)[0])
        at += 4
      try: outs, st = self._serve(h, (sc >> 24) & 31, ins), 0
      except (OSError, KeyError, NotImplementedError): outs, st = [], 1
      packed = bytearray()
      for sz, val in zip(sizes, outs):
        packed += struct.pack("I", sz)
        packed += bytes(-len(packed) % 8) + val[:sz].ljust(sz, b"\0")
      reply = bytes(packed)

  def load_kernel(self, lib:bytes) -> int:
    with self._lock:
      if (cached:=self._loaded_kernels.get(lib)) is not None: return cached[1]
      entry_sym = _extract_entry_symbol(lib)
      kname = f"tg_{hashlib.sha256(lib).hexdigest()[:16]}.so"
      self._images[kname] = lib
      out_dl, err_dl = bytearray(16), bytearray(255)
      self._rpc_invoke(self.rt_handle, RT_LOAD_KERNEL, [bytearray(kname.encode() + b"\0"), bytearray(entry_sym.encode() + b"\0")], [out_dl, err_dl])
      dh, fn_ptr = struct.unpack("<QQ", out_dl)
      if fn_ptr == 0:
        raise RuntimeError(f"DSP dlopen/dlsym failed for {kname}:{entry_sym}: {err_dl.split(b'\0')[0].decode(errors='replace')}")
      self._loaded_kernels[lib] = (dh, fn_ptr)
      return fn_ptr

  def flush_range(self, dsp_va:int, size:int, op:int=2):
    """Explicitly clean/invalidate DSP data cache range (op: 0=FLUSH, 1=INV, 2=FLUSH_INV)."""
    out = bytearray(8)
    self._rpc_invoke(self.rt_handle, RT_FLUSH_RANGE, [bytearray(struct.pack("<QQQ", dsp_va, size, op))], [out])

  def _wait_signal(self, sig:MMIOInterface|memoryview, value:int, timeout:int|None=None):
    # RUN_BATCH is synchronous and flushes DSP dcache before returning, so timeline must already be updated.
    if sig[0] < value: raise RuntimeError(f"DSP batch did not complete (timeline={sig[0]} < expected={value})")

  def _close_session(self):
    if self.rpc_fd >= 0:
      if self.rt_handle:
        with contextlib.suppress(OSError): self._rpc_invoke(self.rt_handle, RT_CLOSE)
        with contextlib.suppress(OSError):
          self._rpc_invoke(LOADER, LOADER_CLOSE, [bytearray(struct.pack("II", self.rt_handle, 255))], [bytearray(8), bytearray(255)])
        self.rt_handle = 0
      with contextlib.suppress(OSError): self._rpc_invoke(PROCESS, PROCESS_EXIT)
      if self._listener is not None: self._listener.join(2)
      time.sleep(0.1)
      os.close(self.rpc_fd)
      self.rpc_fd = -1
    if self._shell_map is not None:
      with contextlib.suppress(BufferError, ValueError): self._shell_map.close()
      self._shell_map = None
    if self._shell_fd >= 0:
      with contextlib.suppress(OSError): os.close(self._shell_fd)
      self._shell_fd = -1

  def finalize(self):
    if getenv("MOCKDSP"): return
    with contextlib.suppress(Exception): super().finalize()
    self._close_session()

# ***** Mock DSP (qemu-hexagon-static) *****

class DSPBuffer:
  def __init__(self, va_addr:int, size:int): self.va_addr, self.size = va_addr, size

mockdsp_boilerplate = '''/* DSP boilerplate */ static long syscall(long r0, long r1, long r2, long r3, long r4, long r5, long r6) {
long retval; __asm__ volatile("r0 = %1; r1 = %2; r2 = %3; r3 = %4; r4 = %5; r5 = %6; r6 = %7; trap0(#1); %0 = r0" : "=r" (retval)
  : "r" (r0), "r" (r1), "r" (r2), "r" (r3), "r" (r4), "r" (r5), "r" (r6) : "r0", "r1", "r2", "r3", "r4", "r5", "r6"); return retval; }
static int read(int fd, void* buf, int len) {{ return syscall(fd, (long)buf, len, 0, 0, 0, 63); }}
static int write(int fd, void* buf, int len) {{ return syscall(fd, (long)buf, len, 0, 0, 0, 64); }}
static int exit(int ret) {{ return syscall(ret, 0, 0, 0, 0, 0, 93); }}
static unsigned int inscount(void) {{ unsigned int ret; __asm__ volatile(".word 0x6a15c000; %0 = R0" : "=r" (ret) : : "r0"); return ret; }}
static void *mmap2(void *addr, unsigned int length, int prot, int flags, int fd, unsigned long offset) {{
return (void*)syscall((long)addr, length, prot, flags, fd, offset, 222); }}'''

class MockDSPRenderer(DSPRenderer):
  extra_args = []
  def __init__(self, target:Target):
    self.target, self.compiler = target, DSPCompiler(arch=target.arch or "v65", mock=True)
  def _render_defines(self, uops) -> list[str]: return ClangRenderer._render_defines(self, uops)
  def render_kernel(self, function_name, kernel, bufs, uops, prefix=None) -> str:
    return ClangRenderer.render_kernel(self, function_name, kernel, bufs, uops, prefix)
  def _render_entry(self, function_name:str, bufs:list[tuple[str,tuple[UOp,bool]]]) -> str:
    msrc = [mockdsp_boilerplate, "void _start(void) {"]
    for i, b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL:
        sz = b[1][0].max_numel() * b[1][0].dtype.itemsize
        msrc.append(f"void *buf{i} = mmap2(0, {sz}, 3, 0x21, -1, 0); for(int rd = 0; rd < {sz}; rd += read(0, buf{i}+rd, {sz}-rd));")
      else:
        msrc.append(f"{self._render_dtype(b[1][0].dtype)} val{i}; read(0, &val{i}, {b[1][0].dtype.itemsize});")
    msrc.append("unsigned int st = inscount();")
    params = [(f"(void*)buf{i}" if b[1][0].addrspace == AddrSpace.GLOBAL else f"val{i}") for i, b in enumerate(bufs)]
    msrc.append(f"{function_name}({', '.join(params)});")
    msrc.append("unsigned int et = inscount() - st; write(1, &et, sizeof(et));")
    for i, b in enumerate(bufs):
      if b[1][0].addrspace == AddrSpace.GLOBAL: msrc.append(f"write(1, buf{i}, {b[1][0].max_numel()*b[1][0].dtype.itemsize});")
    msrc.append("exit(0); }")
    return "\n".join(msrc)

class MockDSPProgram(Program[DSPDevice]):
  def __init__(self, dev:DSPDevice, obj:TinyELF, links=None): self.lib, self.signature = obj.lib, obj.signature
  def __call__(self, *args, global_size:tuple[int,int,int]=(1,1,1), local_size:tuple[int,int,int]=(1,1,1), wait=False, **kw):
    with tempfile.NamedTemporaryFile(suffix=".out") as dsp_lib:
      dsp_lib.write(self.lib); dsp_lib.flush(); os.chmod(dsp_lib.name, 0o0777)
      proc = subprocess.run(["qemu-hexagon-static", *(["-strace"] if DEBUG >= 5 else []), dsp_lib.name],
        input=b"".join(struct.pack(unwrap(dt.fmt), x) if a is AddrSpace.ALU else bytes(to_mv(x.va_addr, x.size))
                       for x, (_, a, dt, _) in zip(args, self.signature)), stdout=subprocess.PIPE, check=True)
    offset = 4
    for x in (x for x, (_, a, _, _) in zip(args, self.signature) if a is not AddrSpace.ALU):
      to_mv(x.va_addr, x.size)[:] = proc.stdout[offset:offset + x.size]
      offset += x.size
    assert offset == len(proc.stdout)
    return struct.unpack("I", proc.stdout[0:4])[0] / 1e9
