"""Small hardware measurements on a Dragon: run.py hmx|memory PROGRAM.so. Stop openpilot first.
hmx checks the output rule of the matrix engine. memory measures DDR to VTCM copies."""
import os, struct, sys
import numpy as np
sys.path.insert(0, os.environ.get('OPENPILOT', '/data/openpilot'))
from openpilot.selfdrive.modeld.dragon_backend import MODELS
from openpilot.selfdrive.modeld.fastrpc import Session, SharedMemory


def hmx(call):
  rng = np.random.default_rng(1); k = 64
  a, w = rng.integers(0, 65536, (32, k)), rng.integers(-128, 128, (k, 32))
  activation = a.reshape(16, 2, k // 32, 32).transpose(2, 0, 3, 1).astype(np.uint16)                    # tile, site pair, channel, site
  weight = w.reshape(k // 32, 8, 4, 32).transpose(0, 1, 3, 2).astype(np.int8)
  cases = [(e, m) for e in (*range(5), *range(13, 19)) for m in (0, 1, 500, 1023)]; words = np.zeros((len(cases), 2, 32), np.uint32)
  for b, (e, m) in zip(words, cases):
    scale = 2.0**(e - 15) * (1 + m / 1024) / 512
    b[0], b[1] = e << 10 | m, (-128 * w.sum(0) + np.round(min(32768 / scale / 256, 2**30)) + rng.integers(-50, 50, 32)).astype(np.int64).astype(np.int32).view(np.uint32)
  shared = [SharedMemory(x.nbytes) for x in (activation, weight, words)]; out = SharedMemory(len(cases) * 2048)
  for s, x in zip(shared, (activation, weight, words)): s.map[:x.nbytes] = x.tobytes()
  call([(s, 0, x.nbytes) for s, x in zip(shared, (activation, weight, words))], [(out, 0, len(cases) * 2048)])
  got = np.frombuffer(out.map, np.uint16, len(cases) * 1024).reshape(len(cases), 16, 32, 2).transpose(0, 1, 3, 2).reshape(len(cases), 32, 32).astype(np.int64)
  t = ((a & 255) @ w >> 8) + (a >> 8) @ w + words[:, 1].view(np.int32).astype(np.int64)[:, None]
  e, m = (np.array(x)[:, None, None] for x in zip(*cases))
  want = np.clip(np.where(e >= 8, t << np.maximum(e - 8, 0), t >> np.maximum(8 - e, 0)) * (1024 + m) >> 18, 0, 65535)
  print('different results', np.count_nonzero(got != want), 'of', got.size)


def memory(call):
  rate = lambda us: round(16 * 1.048576e3 / max(1, us), 1)
  for mode in (0, 1, 2):      # 1: DMA, 2: DMA that does not look in the caches for its source
    out = bytearray(64); call([bytearray(struct.pack('i', mode))], [out]); v = struct.unpack('16I', out)
    if not mode: print('HVX copy GB/s: one thread', [rate(x) for x in v[:6]], 'two threads', [rate(x) for x in v[6:11]])
    else: print(f'DMA mode {mode} GB/s: {rate(v[3])}, different words {v[2]}')


mode, program = sys.argv[1:]
session = Session((MODELS / 'driving_npu/fastrpc_shell_unsigned_3').read_bytes())
try:
  handle = session.open('probe.so', open(program, 'rb').read(), 'probe_invoke')
  dict(hmx=hmx, memory=memory)[mode](lambda ins, outs: session.invoke(handle, 2, ins, outs))
  session.close_program(handle)
finally: session.close()
