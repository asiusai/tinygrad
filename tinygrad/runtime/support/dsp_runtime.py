# Resident Hexagon v68 DSP runtime (C source + shared kernel ABI header + linker script).
# Compiled once per device/compiler and loaded into the unsigned CDSP protection domain.
# Self-contained: no proprietary Hexagon SDK headers required.
from __future__ import annotations

# Command buffer opcodes executed by RUN_BATCH (method 5)
CMD_END = 0
CMD_EXEC = 1         # (u32 op, u32 flags, u64 fn_slot_va, u64 args_va)  -- 24 bytes
CMD_SIGNAL = 2       # (u32 op, u32 pad,   u64 addr,       u64 val)      -- 24 bytes
CMD_TIMESTAMP = 3    # (u32 op, u32 pad,   u64 addr)                     -- 16 bytes
CMD_WAIT = 4         # (u32 op, u32 pad,   u64 addr,       u64 val)      -- 24 bytes
CMD_MEM_BARRIER = 5  # (u32 op, u32 pad)                                 --  8 bytes
CMD_CACHE_FLUSH = 6  # (u32 op, u32 size,  u64 addr)                     -- 16 bytes
CMD_CACHE_INV = 7    # (u32 op, u32 size,  u64 addr)                     -- 16 bytes

# Execution flags on CMD_EXEC
FLAG_NEED_HVX = 1    # main thread holds HVX lock (standard tinygrad & single-thread HVX kernels)
FLAG_MULTI_HVX = 2   # 2-worker HVX thread pool active; main thread runs HMX + DMA without HVX lock
FLAG_NO_HMX = 4      # kernel does not require HMX (informational; HMX lock is batch-scoped)

# FastRPC methods exported by dsp_runtime.so (entry: tg_dsp_invoke)
RT_OPEN = 0
RT_CLOSE = 1
RT_INIT_ENGINE = 2   # in[0]={u32 vtcm_bytes} -> out[0]={u64 vtcm_va, u64 vtcm_size, i64 rc}
RT_LOAD_KERNEL = 3   # in[0]=name\0, in[1]=sym\0 -> out[0]={u64 dl_handle, u64 fn_ptr}, out[1]=err_msg
RT_UNLOAD_KERNEL = 4 # in[0]={u64 dl_handle} -> out[0]={i64 rc}
RT_RUN_BATCH = 5     # in[0]={u64 cmdbuf_va, u64 cmdbuf_bytes} -> out[0]={i64 rc, u64 total_us}
RT_FLUSH_RANGE = 6   # in[0]={u64 va, u64 size, u64 op} -> out[0]={i64 rc}

DSP_LD = """PHDRS { code PT_LOAD FLAGS(5); data PT_LOAD FLAGS(6); dyn PT_DYNAMIC FLAGS(6); }
SECTIONS {
  . = 0;
  .text : { *(.text .text.*) } :code
  .plt : { *(.plt) } :code
  .rodata : { *(.rodata .rodata.*) } :code
  .hash : { *(.hash) } :code
  .dynsym : { *(.dynsym) } :code
  .dynstr : { *(.dynstr) } :code
  .rela.dyn : { *(.rela.dyn) } :code
  .rela.plt : { *(.rela.plt) } :code
  . = ALIGN(4096);
  .dynamic : { *(.dynamic) } :data :dyn
  .got : { *(.got) *(.got.plt) } :data
  .data : { *(.data .data.* .sdata .sdata.*) } :data
  .bss : { *(.bss .bss.* .sbss .sbss.*) *(COMMON) } :data
  /DISCARD/ : { *(.note .note.* .comment .gnu.hash) }
}
"""

# Shared C ABI header included at the top of both dsp_runtime.c and compiled Hexagon kernels.
DSP_CTX_HEADER = r"""
#ifndef TINYGRAD_DSP_CTX_H
#define TINYGRAD_DSP_CTX_H
#include <stdint.h>
#include <stddef.h>

typedef struct DspJob {
  void *x, *z, *h, *b;
  const void *p, *q;
  int sites, tiles, hidden, height, width, n, band, per;
} DspJob;

typedef void (*DspWorkFn)(const DspJob *job, int worker, int index);

typedef struct DspDmaDesc {
  uint32_t next;
  uint32_t control;
  uint32_t src;
  uint32_t dst;
} DspDmaDesc;

typedef struct DspCtx {
  uint32_t version;
  uint32_t vtcm_size;
  uint8_t *vtcm;
  uint32_t hmx_grant;
  volatile int *tiles_done;
  volatile int *dead;
  void *scratch[2];

  /* 2-worker HVX thread pool (QCS6490 has 2 hardware HVX contexts) */
  void (*team_reset)(void);
  int  (*post)(DspWorkFn fn, const DspJob *job, int count, int gate, int first, int step, int after);
  void (*finish)(int group_id);
  int  (*complete)(int group_id);
  void (*pause)(void);

  /* Single-thread HVX lock/unlock */
  int  (*hvx_lock)(int wait);
  int  (*hvx_unlock)(void);

  /* Timing, cache, memory, scalar math */
  uint64_t (*time_us)(void);
  void (*dcache_clean_inv)(const void *p, uint32_t n);
  void (*dcache_inv)(const void *p, uint32_t n);
  void *(*memalign)(unsigned align, unsigned size);
  void (*free)(void *p);
  float (*sqrtf_fn)(float);
  float (*expf_fn)(float);

  /* Persistent cross-kernel / cross-batch pointers (e.g. KV cache, ring state) */
  void *user_state[16];
} DspCtx;

typedef void (*DspKernelFn)(DspCtx *ctx, const uint64_t *args);

/* Synchronized release primitives: syncht avoids 1.75x slowdown from Hexagon release(:at) */
static inline __attribute__((unused)) void dsp_store_release(volatile int *p, int v) {
  __asm__ volatile("{ syncht }" ::: "memory");
  *p = v;
}
static inline __attribute__((unused)) int dsp_add_release(volatile int *p, int v) {
  __asm__ volatile("{ syncht }" ::: "memory");
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
static inline __attribute__((unused)) int dsp_load_acquire(volatile int *p) {
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
#endif
"""

# Resident DSP runtime compiled WITHOUT -mhvx so Clang never emits HVX instructions in control code.
DSP_RUNTIME_C = DSP_CTX_HEADER + r"""
typedef unsigned long long Handle;
typedef union { struct { void *p; unsigned n; } b; Handle h; } Arg;

/* External symbols resolved from fastrpc_shell_unsigned_3 */
extern void *dlopen(const char *name, int flags);
extern void *dlsym(void *handle, const char *symbol);
extern char *dlerror(void);
extern int dlclose(void *handle);
extern void *malloc(size_t);
extern void *memalign(unsigned, unsigned);
extern void free(void *);
extern void *memset(void *, int, size_t);
extern float sqrtf(float);
extern float expf(float);
extern Handle HAP_perf_get_time_us(void);
extern int HAP_power_set(void *ctx, void *req);
extern int HAP_power_destroy_client(void *ctx) __attribute__((weak));
extern int qurt_hvx_lock(int mode);
extern int qurt_hvx_unlock(void);
extern int qurt_mem_cache_clean(unsigned int addr, unsigned int size, int opcode, int type);

/* Weak compute resource manager symbols (identical to HAP_compute_res.h inline wrappers) */
extern int compute_resource_attr_init_v2(void *attr, unsigned size, unsigned ver) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_hmx_param(void *attr, unsigned char hmx) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(void *attr, unsigned sz, unsigned min_sz, unsigned page_sz) __attribute__((weak));
extern unsigned compute_resource_acquire(void *attr, unsigned timeout_us) __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(void *attr, void **base, unsigned *sz) __attribute__((weak));
extern int compute_resource_hmx_lock(unsigned grant) __attribute__((weak));
extern int compute_resource_hmx_unlock(unsigned grant) __attribute__((weak));
extern int compute_resource_release(unsigned grant) __attribute__((weak));

/* QuRT thread API */
typedef unsigned Thread;
typedef struct {
  char name[16];
  uint8_t partition, stid;
  uint16_t priority;
  uint8_t group, bus;
  uint16_t test;
  unsigned stack_size;
  void *stack;
  uint16_t detach;
} ThreadAttr;
extern int qurt_thread_create(Thread *, ThreadAttr *, void (*)(void *), void *);
extern int qurt_thread_join(Thread, int *);
extern int qurt_thread_get_priority(Thread);
extern Thread qurt_thread_get_id(void);
extern void qurt_thread_exit(int);
extern int qurt_futex_wait(void *lock, int val);
extern int qurt_futex_wake(void *lock, int n_to_wake);

/* Engine state */
static struct {
  void *power;
  unsigned grant;
  uint8_t *vtcm;
  unsigned vtcm_size;
} E;

static int open_engine(unsigned vtcm_bytes) {
  if (E.grant) return 0;
  /* HAP_power_request_t is 120 bytes (verified against Hexagon SDK 6.4.0.2 ABI) */
  uint8_t r[120];
  E.power = malloc(1);
  memset(r, 0, sizeof(r));
  r[0] = 12; /* HAP_power_set_DCVS_v3 */
  r[8] = 1;  /* set_dcvs_enable */
  r[9] = 0;  /* dcvs_enable = 0 */
  r[10] = 16; /* HAP_DCVS_V2_PERFORMANCE_MODE */
  r[11] = 1; /* set_latency */
  *(int32_t *)(r + 12) = 100; /* latency = 100 us */
  r[16] = 1; /* set_core_params */
  r[20] = r[21] = r[22] = 7; /* target/min/max = HAP_DCVS_VCORNER_TURBO_PLUS */
  r[36] = 1; /* set_bus_params */
  r[40] = r[41] = r[42] = 7; /* target/min/max = HAP_DCVS_VCORNER_TURBO_PLUS */
  int rc = HAP_power_set(E.power, r);

  memset(r, 0, sizeof(r));
  r[0] = 2; /* HAP_power_set_HVX */
  r[8] = 1; /* power_up */
  rc |= HAP_power_set(E.power, r);

  memset(r, 0, sizeof(r));
  r[0] = 13; /* HAP_power_set_HMX */
  r[8] = 1;  /* power_up */
  rc |= HAP_power_set(E.power, r);

  uint64_t attr[20];
  memset(attr, 0, sizeof(attr));
  int inited = 0;
  if (compute_resource_attr_init_v2) inited = (compute_resource_attr_init_v2(attr, sizeof(attr), 0x0300) == 0);
  if (!inited && compute_resource_attr_init) compute_resource_attr_init(attr);
  if (compute_resource_attr_set_hmx_param) compute_resource_attr_set_hmx_param(attr, 1);
  if (compute_resource_attr_set_vtcm_param_v2) compute_resource_attr_set_vtcm_param_v2(attr, vtcm_bytes, vtcm_bytes, vtcm_bytes);
  if (!compute_resource_acquire || !(E.grant = compute_resource_acquire(attr, 100000))) return 2;
  void *base = 0;
  unsigned got_sz = 0;
  if (compute_resource_attr_get_vtcm_ptr_v2) compute_resource_attr_get_vtcm_ptr_v2(attr, &base, &got_sz);
  E.vtcm = (uint8_t *)base;
  E.vtcm_size = got_sz ? got_sz : vtcm_bytes;
  return rc;
}

static void close_engine(void) {
  if (E.grant && compute_resource_release) compute_resource_release(E.grant);
  if (E.power) {
    if (HAP_power_destroy_client) HAP_power_destroy_client(E.power);
    free(E.power);
  }
  E.grant = 0;
  E.power = 0;
  E.vtcm = 0;
  E.vtcm_size = 0;
}

/* Cache helpers */
static void rt_dcache_clean_inv(const void *p, uint32_t n) {
  uintptr_t a = (uintptr_t)p & ~31u;
  uintptr_t e = ((uintptr_t)p + n + 31u) & ~31u;
  for (; a < e; a += 32) __asm__ volatile("dccleaninva(%0)" :: "r"(a) : "memory");
  __asm__ volatile("syncht" ::: "memory");
}
static void rt_dcache_inv(const void *p, uint32_t n) {
  uintptr_t a = (uintptr_t)p & ~31u;
  uintptr_t e = ((uintptr_t)p + n + 31u) & ~31u;
  for (; a < e; a += 32) __asm__ volatile("dcinva(%0)" :: "r"(a) : "memory");
  __asm__ volatile("syncht" ::: "memory");
}

/* 2-worker HVX thread pool (matches openpilot big/team.h for zero-compromise speed) */
enum { WORKERS = 2, GROUPS = 64, URGENT = 0, LATER = 1, QUEUES = 2 };

typedef struct {
  DspWorkFn fn;
  DspJob job;
  int count, gate, first, step, after, taken, done;
} Group;

typedef struct {
  Group g[GROUPS];
  int posted, current;
} Queue;

static struct {
  Queue q[QUEUES];
  volatile int lock;
  volatile int stop;
  volatile int epoch;
  volatile int awake;
  volatile int shutdown;
  int spawned;
  Thread thread[WORKERS];
  int active;
} team;

static volatile int g_tiles_done;
static volatile int g_dead;
static uint64_t g_batch_started;
static uint8_t worker_stacks[WORKERS][32768] __attribute__((aligned(128)));

static void rt_pause(void) {
  static unsigned turns;
  __asm__ volatile("{ pause(#8) }");
  if (!(++turns & 1023) && HAP_perf_get_time_us() - g_batch_started > 2000000ULL)
    __atomic_store_n(&g_dead, 1, __ATOMIC_RELAXED);
}

static int rt_complete(int id) {
  if (id < 0 || dsp_load_acquire(&g_dead)) return 1;
  Queue *q = &team.q[id & 3];
  const int n = id >> 2;
  if (n <= dsp_load_acquire(&q->posted) - GROUPS - 1) return 1;
  Group *g = &q->g[n % GROUPS];
  return dsp_load_acquire(&g->done) >= g->count;
}

static Group *next_task(int *index) {
  Group *found = 0;
  while (__atomic_exchange_n(&team.lock, 1, __ATOMIC_ACQUIRE) && !dsp_load_acquire(&g_dead)) rt_pause();
  for (int k = 0; k < QUEUES && !found; k++) {
    Queue *q = &team.q[k];
    while (q->current < dsp_load_acquire(&q->posted)) {
      Group *g = &q->g[q->current % GROUPS];
      if (g->taken == g->count) { q->current++; continue; }
      if ((!g->gate || dsp_load_acquire(&g_tiles_done) - (g->first + g->taken * g->step) >= 0) && rt_complete(g->after)) {
        *index = g->taken++;
        found = g;
      }
      break;
    }
  }
  __asm__ volatile("{ syncht }" ::: "memory");
  __atomic_exchange_n(&team.lock, 0, __ATOMIC_RELAXED);
  return found;
}

static void worker_entry(void *arg) {
  const int me = (int)(uintptr_t)arg;
  int seen = 0;
  for (;;) {
    while (dsp_load_acquire(&team.epoch) == seen) {
      if (dsp_load_acquire(&team.shutdown)) qurt_thread_exit(0);
      qurt_futex_wait((void *)&team.epoch, seen);
    }
    seen = dsp_load_acquire(&team.epoch);
    if (dsp_load_acquire(&team.shutdown)) qurt_thread_exit(0);
    qurt_hvx_lock(1);
    for (;;) {
      int i;
      Group *g = next_task(&i);
      if (!g) {
        if (dsp_load_acquire(&team.stop) || dsp_load_acquire(&g_dead)) break;
        rt_pause();
        continue;
      }
      g->fn(&g->job, me, i);
      dsp_add_release(&g->done, 1);
    }
    qurt_hvx_unlock();
    dsp_add_release(&team.awake, -1);
  }
}

static int rt_post(DspWorkFn fn, const DspJob *job, int count, int gate, int first, int step, int after) {
  const int queue = gate ? URGENT : LATER;
  Queue *q = &team.q[queue];
  const int n = q->posted;
  Group *g = &q->g[n % GROUPS];
  if (n >= GROUPS)
    while ((dsp_load_acquire(&g->done) < g->count || dsp_load_acquire(&q->current) <= n - GROUPS) && !dsp_load_acquire(&g_dead)) rt_pause();
  g->fn = fn;
  g->job = *job;
  g->count = count;
  g->gate = gate;
  g->first = first;
  g->step = step;
  g->after = after;
  g->taken = g->done = 0;
  dsp_store_release(&q->posted, n + 1);
  return n * 4 + queue;
}

static void rt_finish(int id) {
  while (!rt_complete(id)) rt_pause();
}

static void rt_team_reset(void) {
  for (int k = 0; k < QUEUES; k++) {
    int p = team.q[k].posted;
    if (p > 0) rt_finish((p - 1) * 4 + k);
  }
  dsp_store_release(&g_tiles_done, 0);
}

static void team_spawn(void) {
  if (team.spawned) return;
  memset(&team, 0, sizeof(team));
  uint16_t prio = (uint16_t)qurt_thread_get_priority(qurt_thread_get_id());
  for (int i = 0; i < WORKERS; i++) {
    ThreadAttr a;
    memset(&a, 0, sizeof(a));
    a.name[0] = 'v';
    a.name[1] = (char)('0' + i);
    a.priority = prio;
    a.bus = 1;
    a.test = 0xfffe;
    a.stack_size = sizeof(worker_stacks[i]);
    a.stack = worker_stacks[i];
    qurt_thread_create(&team.thread[i], &a, worker_entry, (void *)(uintptr_t)i);
  }
  team.spawned = 1;
}

static void team_destroy(void) {
  if (!team.spawned) return;
  dsp_store_release(&team.shutdown, 1);
  dsp_add_release(&team.epoch, 1);
  qurt_futex_wake((void *)&team.epoch, WORKERS);
  for (int i = 0; i < WORKERS; i++) {
    int st = 0;
    qurt_thread_join(team.thread[i], &st);
  }
  team.spawned = 0;
}

static void team_start(void) {
  if (team.active) return;
  if (!team.spawned) team_spawn();
  memset(&team.q, 0, sizeof(team.q));
  team.lock = 0;
  team.stop = 0;
  g_tiles_done = 0;
  dsp_store_release(&team.awake, WORKERS);
  dsp_add_release(&team.epoch, 1);
  qurt_futex_wake((void *)&team.epoch, WORKERS);
  team.active = 1;
}

static void team_stop(void) {
  if (!team.active) return;
  dsp_store_release(&team.stop, 1);
  while (dsp_load_acquire(&team.awake) > 0) __asm__ volatile("{ pause(#8) }");
  team.active = 0;
}

static uint64_t rt_time_us(void) { return HAP_perf_get_time_us(); }

static DspCtx g_ctx;

static void init_ctx(void) {
  g_ctx.version = 1;
  g_ctx.vtcm_size = E.vtcm_size;
  g_ctx.vtcm = E.vtcm;
  g_ctx.hmx_grant = E.grant;
  g_ctx.tiles_done = &g_tiles_done;
  g_ctx.dead = &g_dead;
  g_ctx.team_reset = rt_team_reset;
  g_ctx.post = rt_post;
  g_ctx.finish = rt_finish;
  g_ctx.complete = rt_complete;
  g_ctx.pause = rt_pause;
  g_ctx.hvx_lock = qurt_hvx_lock;
  g_ctx.hvx_unlock = qurt_hvx_unlock;
  g_ctx.time_us = rt_time_us;
  g_ctx.dcache_clean_inv = rt_dcache_clean_inv;
  g_ctx.dcache_inv = rt_dcache_inv;
  g_ctx.memalign = memalign;
  g_ctx.free = free;
  g_ctx.sqrtf_fn = sqrtf;
  g_ctx.expf_fn = expf;
}

static int run_batch(const uint8_t *buf, uint32_t len, uint64_t *elapsed_out) {
  if (!E.grant) {
    int rc = open_engine(2u << 20);
    if (rc) return rc;
    init_ctx();
  }
  g_dead = 0;
  g_tiles_done = 0;
  g_batch_started = HAP_perf_get_time_us();
  uint64_t t0 = g_batch_started;

  if (compute_resource_hmx_lock) compute_resource_hmx_lock(E.grant);

  /* hvx_mode: 0=none, 1=main thread holds HVX, 2=2-worker pool holds both HVX contexts */
  int hvx_mode = 0;
  uint32_t off = 0;
  int rc = 0;

  while (off + 4 <= len) {
    uint32_t op = *(const uint32_t *)(buf + off);
    if (op == 0 /* CMD_END */) break;
    if (op == 1 /* CMD_EXEC */) {
      if (off + 24 > len) { rc = -10; break; }
      uint32_t flags = *(const uint32_t *)(buf + off + 4);
      uint64_t fn_slot_va = *(const uint64_t *)(buf + off + 8);
      uint64_t args_va = *(const uint64_t *)(buf + off + 16);
      off += 24;

      int want_mode = (flags & 2u /* FLAG_MULTI_HVX */) ? 2 : 1;
      if (hvx_mode != want_mode) {
        if (hvx_mode == 2) team_stop();
        else if (hvx_mode == 1) qurt_hvx_unlock();
        if (want_mode == 2) team_start();
        else qurt_hvx_lock(1);
        hvx_mode = want_mode;
      }

      uint64_t fn_ptr = *(const uint64_t *)(uintptr_t)fn_slot_va;
      if (!fn_ptr) { rc = -11; break; }
      DspKernelFn fn = (DspKernelFn)(uintptr_t)fn_ptr;
      fn(&g_ctx, (const uint64_t *)(uintptr_t)args_va);
      if (dsp_load_acquire(&g_dead)) { rc = 7; break; }
    } else if (op == 2 /* CMD_SIGNAL */) {
      if (off + 24 > len) { rc = -12; break; }
      uint64_t addr = *(const uint64_t *)(buf + off + 8);
      uint64_t val = *(const uint64_t *)(buf + off + 16);
      off += 24;
      if (hvx_mode == 2) rt_team_reset();
      __asm__ volatile("{ syncht }" ::: "memory");
      *(volatile uint64_t *)(uintptr_t)addr = val;
    } else if (op == 3 /* CMD_TIMESTAMP */) {
      if (off + 16 > len) { rc = -13; break; }
      uint64_t addr = *(const uint64_t *)(buf + off + 8);
      off += 16;
      if (hvx_mode == 2) rt_team_reset();
      *(volatile uint64_t *)(uintptr_t)addr = HAP_perf_get_time_us();
    } else if (op == 4 /* CMD_WAIT */) {
      if (off + 24 > len) { rc = -14; break; }
      uint64_t addr = *(const uint64_t *)(buf + off + 8);
      uint64_t val = *(const uint64_t *)(buf + off + 16);
      off += 24;
      while (*(volatile uint64_t *)(uintptr_t)addr < val && !dsp_load_acquire(&g_dead)) {
        rt_dcache_inv((const void *)(uintptr_t)addr, 8);
        rt_pause();
      }
      if (dsp_load_acquire(&g_dead)) { rc = 7; break; }
    } else if (op == 5 /* CMD_MEM_BARRIER */) {
      off += 8;
      if (hvx_mode == 2) rt_team_reset();
      __asm__ volatile("{ syncht }" ::: "memory");
    } else if (op == 6 /* CMD_CACHE_FLUSH */) {
      if (off + 16 > len) { rc = -15; break; }
      uint32_t sz = *(const uint32_t *)(buf + off + 4);
      uint64_t addr = *(const uint64_t *)(buf + off + 8);
      off += 16;
      if (hvx_mode == 2) rt_team_reset();
      __asm__ volatile("{ syncht }" ::: "memory");
      rt_dcache_clean_inv((const void *)(uintptr_t)addr, sz);
    } else if (op == 7 /* CMD_CACHE_INV */) {
      if (off + 16 > len) { rc = -17; break; }
      uint32_t sz = *(const uint32_t *)(buf + off + 4);
      uint64_t addr = *(const uint64_t *)(buf + off + 8);
      off += 16;
      rt_dcache_inv((const void *)(uintptr_t)addr, sz);
    } else {
      rc = -16;
      break;
    }
  }

  if (hvx_mode == 2) team_stop();
  else if (hvx_mode == 1) qurt_hvx_unlock();
  if (compute_resource_hmx_unlock) compute_resource_hmx_unlock(E.grant);

  /* Clean & invalidate DSP L1+L2 dcache once per batch: makes all DSP writes immediately visible
     to dma-coherent ARM64 CPU (0.04 ms zero-copy mmap reads) and leaves DSP cache clean for next batch. */
  qurt_mem_cache_clean(0, 0, 4 /* QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL */, 1 /* QURT_MEM_DCACHE */);
  *elapsed_out = HAP_perf_get_time_us() - t0;
  return rc;
}

int tg_dsp_invoke(Handle h, unsigned sc, Arg *a) {
  (void)h;
  unsigned method = (sc >> 24) & 31, ins = (sc >> 16) & 255, outs = (sc >> 8) & 255;
  if (method == 0 /* RT_OPEN */) {
    if (outs && a && a[ins].b.n >= 8) *(Handle *)a[ins].b.p = 1;
    return 0;
  }
  if (method == 1 /* RT_CLOSE */) {
    team_destroy();
    close_engine();
    return 0;
  }
  if (method == 2 /* RT_INIT_ENGINE */) {
    uint32_t vtcm_bytes = (ins >= 1 && a[0].b.n >= 4) ? *(const uint32_t *)a[0].b.p : (2u << 20);
    int rc = open_engine(vtcm_bytes);
    if (!rc) init_ctx();
    if (outs >= 1 && a[ins].b.n >= 24) {
      uint64_t *out = (uint64_t *)a[ins].b.p;
      out[0] = (uint64_t)(uintptr_t)E.vtcm;
      out[1] = (uint64_t)E.vtcm_size;
      out[2] = (uint64_t)(int64_t)rc;
    }
    return 0;
  }
  if (method == 3 /* RT_LOAD_KERNEL */) {
    const char *name = (const char *)a[0].b.p;
    const char *sym = (const char *)a[1].b.p;
    void *dh = dlopen(name, 2 /* RTLD_NOW */);
    void *fn = dh ? dlsym(dh, sym) : 0;
    uint64_t *out = (uint64_t *)a[ins].b.p;
    out[0] = (uint64_t)(uintptr_t)dh;
    out[1] = (uint64_t)(uintptr_t)fn;
    if (!fn && outs >= 2) {
      const char *e = dlerror();
      char *dst = (char *)a[ins + 1].b.p;
      unsigned n = a[ins + 1].b.n, i = 0;
      if (e && n) { while (i + 1 < n && e[i]) { dst[i] = e[i]; i++; } dst[i] = 0; }
    }
    return 0;
  }
  if (method == 4 /* RT_UNLOAD_KERNEL */) {
    void *dh = (void *)(uintptr_t)(*(const uint64_t *)a[0].b.p);
    int rc = dh ? dlclose(dh) : 0;
    if (outs >= 1 && a[ins].b.n >= 8) *(int64_t *)a[ins].b.p = rc;
    return 0;
  }
  if (method == 5 /* RT_RUN_BATCH */) {
    const uint64_t *in = (const uint64_t *)a[0].b.p;
    const uint8_t *cmdbuf = (const uint8_t *)(uintptr_t)in[0];
    uint32_t cmdlen = (uint32_t)in[1];
    uint64_t us = 0;
    int rc = run_batch(cmdbuf, cmdlen, &us);
    if (outs >= 1 && a[ins].b.n >= 16) {
      int64_t *out = (int64_t *)a[ins].b.p;
      out[0] = rc;
      out[1] = (int64_t)us;
    }
    return rc;
  }
  if (method == 6 /* RT_FLUSH_RANGE */) {
    const uint64_t *in = (const uint64_t *)a[0].b.p;
    int rc = qurt_mem_cache_clean((unsigned int)in[0], (unsigned int)in[1], (int)in[2], 1);
    if (outs >= 1 && a[ins].b.n >= 8) *(int64_t *)a[ins].b.p = rc;
    return 0;
  }
  return -2;
}
"""
