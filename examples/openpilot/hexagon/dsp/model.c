// The complete driving model in one DSP call, and the driver monitoring model in another. compile_npu.py writes the model sections in the order of the calls below.
#include "policy.h"
#include "HAP_compute_res.h"
#include "HAP_power.h"
typedef unsigned long long Handle;
typedef union { struct { void *p; unsigned n; } b; Handle h; } Arg;
extern int qurt_hvx_lock(int), qurt_hvx_unlock(void);
extern Handle HAP_perf_get_time_us(void);
extern void *memalign(unsigned, unsigned);
extern void free(void *);

enum { CAMERA = 2 * 6 * 128 * 256, VTCM = 2 << 20 };
static struct { uint8_t *model, *vision; unsigned size, loaded, grant, param_bytes; void *power; V *vtcm; const float *params; const uint32_t *sizes; const uint8_t *chunks; int count, at; uint8_t *frames[5]; } S;

// The weight stream of the driving vision, see spw()
enum { WSLOT = 768, WCHUNKS = 192, WRING = 32 };   // vectors of a slot: the weights of one output tile of the widest layer
struct WeightStream {
  const V *src[WCHUNKS]; unsigned bytes[WCHUNKS]; int count, planning;    // the chunks of one frame. The load finds them
  int queued, used, slots; V *place[WRING]; Dma d[WRING] __attribute__((aligned(64))); Dma *tail;
};
static struct WeightStream ws;

#ifdef SHARED                                            // the program of the big model owns the engine
extern int shared_engine(unsigned *grant, void **vtcm);
static int open_engine(void) { return shared_engine(&S.grant, (void **)&S.vtcm); }
#else
static int open_engine(void) {
  HAP_power_request_t r = {0};
  S.power = HAP_utils_create_context();
  r.type = HAP_power_set_DCVS_v3;
  r.dcvs_v3.set_dcvs_enable = 1; r.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
  r.dcvs_v3.set_latency = 1; r.dcvs_v3.latency = 100;
  r.dcvs_v3.set_core_params = r.dcvs_v3.set_bus_params = 1;
  r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner = r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
  r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner = r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
  int rc = HAP_power_set(S.power, &r);
  memset(&r, 0, sizeof(r)); r.type = HAP_power_set_HVX; r.hvx.power_up = 1; rc |= HAP_power_set(S.power, &r);
  memset(&r, 0, sizeof(r)); r.type = HAP_power_set_HMX; r.hmx.power_up = 1; rc |= HAP_power_set(S.power, &r);
  compute_res_attr_t a; unsigned size = 0; void *base = 0;
  HAP_compute_res_attr_init(&a);
  HAP_compute_res_attr_set_hmx_param(&a, 1);
  HAP_compute_res_attr_set_vtcm_param_v2(&a, VTCM, VTCM, VTCM);
  if (rc || !(S.grant = HAP_compute_res_acquire(&a, 100000))) return rc ? rc : 2;
  HAP_compute_res_attr_get_vtcm_ptr_v2(&a, &base, &size);
  S.vtcm = base;
  return base && size >= VTCM ? 0 : 3;
}

#endif

// ***** worker threads *****
// The threads live for one call. They wait in a short pause loop between layers.
enum { WORKERS = 2 };      // QCS6490 has two vector contexts. A third thread waits for one forever.
typedef unsigned Thread;
extern int pthread_create(Thread *, const void *, void *(*)(void *), void *), pthread_join(Thread, void **);
static struct { Work fn; int count, next, busy, round, stop; Thread thread[WORKERS]; } team;
#define LOAD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
static void take(int worker) { for (int i; (i = __atomic_fetch_add(&team.next, 1, __ATOMIC_ACQ_REL)) < team.count;) team.fn(worker, i); }
static void *worker_main(void *arg) {
  const int worker = (int)(uintptr_t)arg;
  if (qurt_hvx_lock(1)) return 0;
  __atomic_fetch_sub(&team.busy, 1, __ATOMIC_ACQ_REL);
  for (int seen = 0;;) {
    while (LOAD(team.round) == seen) __asm__ volatile("{ pause(#40) }");
    seen = LOAD(team.round);
    if (team.stop) break;
    take(worker);
    __atomic_fetch_sub(&team.busy, 1, __ATOMIC_ACQ_REL);
  }
  qurt_hvx_unlock();
  return 0;
}
static void settle(void) { while (LOAD(team.busy)) __asm__ volatile("{ pause(#8) }"); }
static void team_start(void) {
  memset(&team, 0, sizeof(team)); team.busy = WORKERS - 1;
  for (int i = 1; i < WORKERS; i++) pthread_create(&team.thread[i], 0, worker_main, (void *)(uintptr_t)i);
  settle();
}
static void team_stop(void) {
  team.stop = 1; __atomic_fetch_add(&team.round, 1, __ATOMIC_ACQ_REL);
  for (int i = 1; i < WORKERS; i++) pthread_join(team.thread[i], 0);
}
static void start(Work fn) {                    // the other threads run fn once each. settle() waits for them
  team.fn = fn; team.count = WORKERS - 1; team.next = 0; team.busy = WORKERS - 1;
  __atomic_fetch_add(&team.round, 1, __ATOMIC_ACQ_REL);
}
static void together(Work fn, int count) {
  if (ws.planning) return;
  team.fn = fn; team.count = count; team.next = 0; team.busy = WORKERS - 1;
  __atomic_fetch_add(&team.round, 1, __ATOMIC_ACQ_REL);
  take(0); settle();
}

// ***** model sections *****
static const uint8_t *cursor;
static const V *section(int vectors) { const V *p = (const V *)cursor; cursor += vectors * 128; return p; }
static __attribute__((noinline)) void load(V *dst, const V *src, int count) {   // DDR to VTCM
  for (int i = 0; i < count; i += 8) {
    // A prefetch outside of the mapped memory stops the DSP process.
    if (!(i & 63) && i + 64 < count) Q6_l2fetch_AP((void *)(src + i + 64), ((uint64_t)128 << 32) | (128u << 16) | (count - i - 64 < 64 ? count - i - 64 : 64));
    for (int j = i; j < i + 8 && j < count; j++) dst[j] = src[j];
  }
}

// VTCM plan: work tensors from the bottom, layer weights from the top.
static const V *table;
static V *scratch;      // two HMX tiles for the low passes, then 128 vectors for each thread
enum { SCRATCH = LOW + 128 * WORKERS };
static V *weights;      // the space for the weights of one layer
static __attribute__((noinline)) void pw(const V *in, const V *skip, V *out, int tiles, int in_tiles, int out_tiles) {
  const int size = EVEN(in_tiles) * out_tiles * 16;
  const V *bias = section(out_tiles * 4), *w = section(size);
  // The HMX operations read whole 2 KB pages: keep the weights aligned and put the bias words behind them.
  V *aligned = (V *)(((uintptr_t)weights + 2047) & ~2047u), *words = aligned + size;
  load(aligned, w, size); load(words, bias, out_tiles * 4);
  pointwise(in, (const uint8_t *)aligned, (const uint32_t *)words, skip, out, scratch, tiles, in_tiles, out_tiles);
}
// ***** weight stream of the driving vision *****
// Its pointwise layers read their weights from slots at the top of VTCM. DMA fills the slots in layer order while the layers before them run.
// A chunk has the weights of whole output tiles. The tensors of later stages are smaller: their slots reach further down.
static void ws_queue(V *slot) {
  if (ws.queued == ws.count) return;
  const int i = ws.queued++;
  volatile Dma *d = &ws.d[i % WRING];
  ws.place[i % WRING] = slot;
  d->next = 0; d->control = ws.bytes[i] | 1u << 29; d->src = (uint32_t)(uintptr_t)ws.src[i]; d->dst = (uint32_t)(uintptr_t)slot;
  __asm__ volatile("{ release(%0):st }" : : "r"(d) : "memory");
  if (!ws.tail) __asm__ volatile("dmstart(%0)" : : "r"(d) : "memory");
  else __asm__ volatile("dmlink(%0,%1)" : : "r"(ws.tail), "r"(d) : "memory");
  ws.tail = (Dma *)d;
}
static void ws_grow(const V *bottom) {           // add the free slots above bottom
  if (ws.planning) return;
  for (V *slot; (slot = S.vtcm + VTCM / 128 - (ws.slots + 1) * WSLOT) >= bottom; ws.slots++) ws_queue(slot);
}
static void ws_arrive(int i) { volatile Dma *d = &ws.d[i % WRING]; unsigned s; while (!(d->control >> 31)) __asm__ volatile("%0=dmpoll" : "=r"(s) : : "memory"); }
static void ws_drain(void) { for (int i = ws.used; i < ws.queued; i++) ws_arrive(i); }
static __attribute__((noinline)) void spw(const V *in, const V *skip, V *out, int tiles, int in_tiles, int out_tiles) {
  const int plane = EVEN(in_tiles) * 1024, per = WSLOT * 128 / (2 * plane);
  const V *bias = section(out_tiles * 4), *w = section(EVEN(in_tiles) * out_tiles * 16);
  if (ws.planning) {
    for (int n = 0; n < out_tiles && ws.count < WCHUNKS; n += per)
      ws.src[ws.count] = w + n * plane * 2 / 128, ws.bytes[ws.count++] = (out_tiles - n < per ? out_tiles - n : per) * plane * 2;
    return;
  }
  V *words = (V *)(((uintptr_t)weights + 2047) & ~2047u);
  load(words, bias, out_tiles * 4);
  for (int n = 0; n < out_tiles; n += per) {
    ws_arrive(ws.used);
    pointwise_tiles(in, (const uint8_t *)ws.place[ws.used % WRING], (const uint32_t *)words, skip, out, scratch, tiles, in_tiles, out_tiles, n, n + per < out_tiles ? n + per : out_tiles);
    __asm__ volatile("{ syncht }" : : : "memory");
    ws_queue(ws.place[ws.used++ % WRING]);      // the next chunk goes to the free slot
  }
}
// Copy layer parameters to VTCM. The kernels read them in their inner loops.
static const V *local(int vectors, int at) { const V *s = section(vectors); if (!ws.planning) load(weights + at, s, vectors); return weights + at; }
static struct { const V *in, *weights; V *out; const void *channels; int height, width, tiles, channel_tiles, times; } job;
static void gelu_part(int worker, int c) { gelu(job.in, job.out, table, job.channels, job.tiles, job.channel_tiles, c, c + 1); (void)worker; }
static void activate(V *x, int tiles, int channel_tiles) {
  job.in = job.out = x; job.channels = local(channel_tiles * 5, 0); job.tiles = tiles; job.channel_tiles = channel_tiles;
  together(gelu_part, channel_tiles);
}
// A pointwise layer and its gelu, with the same results. The matrix engine finishes one output tile after the other. The other vector thread
// starts the gelu of each finished tile, and the main thread helps when the engine is done. The gelu parameters lie behind the bias words.
static struct { int ready, next; } fuse;
static void fused_gelu(int worker, int index) {
  (void)index;
  for (int c; (c = LOAD(fuse.next)) < job.channel_tiles;) {
    if (c < LOAD(fuse.ready) && __atomic_compare_exchange_n(&fuse.next, &c, c + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) gelu_part(worker, c);
    else __asm__ volatile("{ pause(#8) }");
  }
}
static __attribute__((noinline)) void spw_gelu(const V *in, V *out, int tiles, int in_tiles, int out_tiles) {
  if (ws.planning) { spw(in, 0, out, tiles, in_tiles, out_tiles); activate(out, tiles, out_tiles); return; }
  const int plane = EVEN(in_tiles) * 1024, per = WSLOT * 128 / (2 * plane);
  const V *bias = section(out_tiles * 4);
  section(EVEN(in_tiles) * out_tiles * 16);
  V *words = (V *)(((uintptr_t)weights + 2047) & ~2047u);
  load(words, bias, out_tiles * 4);
  job.in = job.out = out; job.channels = local(out_tiles * 5, (int)(words - weights) + out_tiles * 4); job.tiles = tiles; job.channel_tiles = out_tiles;
  fuse.ready = fuse.next = 0;
  start(fused_gelu);
  for (int n = 0; n < out_tiles; n += per) {
    ws_arrive(ws.used);
    const uint8_t *place = (const uint8_t *)ws.place[ws.used % WRING];
    for (int k = n; k < n + per && k < out_tiles; k++) {
      pointwise_tiles(in, place + (k - n) * plane * 2, (const uint32_t *)words, 0, out, scratch, tiles, in_tiles, out_tiles, k, k + 1);
      __asm__ volatile("{ syncht }" : : : "memory");
      __atomic_store_n(&fuse.ready, k + 1, __ATOMIC_RELEASE);
    }
    ws_queue(ws.place[ws.used++ % WRING]);
  }
  fused_gelu(0, 0);
  settle();
}
// ***** depthwise filters *****
// Blocks of 4 output pairs keep their sums in registers for all filter rows. Stride 1: output pair x reads the input pairs from x - (taps/2+1)/2.
// Stride 2: output site 2x reads the pairs from 2x - pairs/2, and site 2x+1 one pair further.
// times outputs per input channel: output tile c*times+m holds the outputs m of the input channels of tile c.
// Inputs outside of the image read the pad code from 8 vectors of scratch, so the inner loop has no branches.
typedef struct { const V *src; const V *pads; int height, columns, tiles, c; } Inputs;
// Input pairs stride*x - before + k, k < count, of input row iy, for n output pairs from x.
// fast: the stride*n pairs from stride*x lie in one tile. The pairs before and after them can lie in the next tiles.
static inline __attribute__((always_inline)) void input_pairs(Inputs in, V *pairs, int iy, int x, int n, int stride, int before, int count, int fast) {
  const int first = stride * x, middle = stride * n, row = iy * in.columns, inside = (unsigned)iy < (unsigned)in.height;
  const V sign = SIGN;
  if (fast) {
    const int q = row + first, edge = q & 15, base = ((q >> 4) * in.tiles + in.c) * 16 + edge;
    const int ib = edge ? base - before : base + 16 - before - 16 * in.tiles, ia = edge + middle < 16 ? base + middle : base + 16 * in.tiles - edge;
    const V *low = (inside & (first != 0)) ? in.src + ib : in.pads, *at = inside ? in.src + base : in.pads;
    const V *high = (inside & (first + middle != in.columns)) ? in.src + ia : in.pads;
    _Pragma("clang loop unroll(full)") for (int k = 0; k < count; k++)
      pairs[k] = Q6_V_vxor_VV(k < before ? low[k] : k < before + middle ? at[k - before] : high[k - before - middle], sign);
  } else {
    _Pragma("clang loop unroll(full)") for (int k = 0; k < count; k++) {
      const int column = first + k - before, q = row + column;
      pairs[k] = Q6_V_vxor_VV(*(inside && (unsigned)column < (unsigned)in.columns ? in.src + ((q >> 4) * in.tiles + in.c) * 16 + (q & 15) : in.pads), sign);
    }
  }
}
// n output pairs from pair x of output row y. The loop over the filter rows stays: unrolled, the larger filters need more registers than there are.
static inline __attribute__((always_inline)) void depthwise_sites(Inputs inputs, const V *weights, V *dst, int y, int x, int n, int taps, int stride, int fast,
                                                                 int at, int outputs, int o, V bias, V shift) {
  const int pairs = (taps + 1) / 2, odd = stride == 2 ? 1 : (taps / 2 + 1) / 2 - taps / 4;     // the first pair of the odd sites, after the first of the even sites
  const V sign = SIGN;
  V e[4], d[4];
  _Pragma("clang loop unroll(full)") for (int j = 0; j < n; j++) e[j] = d[j] = bias;
  _Pragma("clang loop unroll(disable)") for (int r = 0; r < taps; r++) {
    const V *w = weights + r * pairs * 2;
    V in[2 * 4 + 4];
    input_pairs(inputs, in, stride * y + r - taps / 2, x, n, stride, stride == 2 ? pairs / 2 : (taps / 2 + 1) / 2, stride * (n - 1) + pairs + odd, fast);
    _Pragma("clang loop unroll(full)") for (int i = 0; i < pairs; i++) {
      const V we = w[i], wo = w[stride == 2 ? i : pairs + i];
      _Pragma("clang loop unroll(full)") for (int j = 0; j < n; j++) {
        e[j] = Q6_Vw_vdmpyacc_VwVhVh_sat(e[j], in[stride * j + i], we);
        d[j] = Q6_Vw_vdmpyacc_VwVhVh_sat(d[j], in[stride * j + i + odd], wo);
      }
    }
  }
  _Pragma("clang loop unroll(full)") for (int j = 0; j < n; j++, at++)
    dst[(at / 16 * outputs + o) * 16 + at % 16] = Q6_V_vxor_VV(Q6_Vh_vsat_VwVw(Q6_Vw_vasr_VwVw(d[j], shift), Q6_Vw_vasr_VwVw(e[j], shift)), sign);
}
// Output rows y0..y1-1. fast: all blocks are fast. Otherwise each block reads each pair on its own, and single pairs end the rows.
static inline __attribute__((always_inline)) void depthwise_rows(Inputs inputs, const V *weights, int y0, int y1, int out_columns, int taps, int stride, int fast,
                                                                int outputs, int o, V bias, V shift) {
  for (int y = y0; y < y1; y++) {
    int x = 0;
    _Pragma("clang loop unroll(disable)") for (; x + 4 <= out_columns; x += 4)
      depthwise_sites(inputs, weights, job.out, y, x, 4, taps, stride, fast, y * out_columns + x, outputs, o, bias, shift);
    if (!fast) for (; x < out_columns; x++) depthwise_sites(inputs, weights, job.out, y, x, 1, taps, stride, 0, y * out_columns + x, outputs, o, bias, shift);
  }
}
// Part i: output tile i/2, and half of the output rows
static inline __attribute__((always_inline)) void depthwise_part(int worker, int i, int taps, int stride) {
  const int o = i / 2, pairs = (taps + 1) / 2, outputs = job.channel_tiles * job.times, columns = job.width / 2;
  const int out_height = stride == 2 ? (job.height + 1) / 2 : job.height, out_columns = stride == 2 ? columns / 2 : columns;
  const int y0 = i % 2 ? (out_height + 1) / 2 : 0, y1 = i % 2 ? out_height : (out_height + 1) / 2;
  const DepthwiseChannels *channels = (const DepthwiseChannels *)job.channels + o;
  V *pads = scratch + LOW + 128 * worker;
  for (int k = 0; k < 8; k++) pads[k] = Q6_V_vxor_VV(channels->pad, SIGN);
  const Inputs inputs = {job.in, pads, job.height, columns, job.channel_tiles, o / job.times};
  const V *weights = job.weights + o * taps * pairs * 2, bias = channels->bias, shift = channels->shift;
  if (columns % (4 * stride) == 0) depthwise_rows(inputs, weights, y0, y1, out_columns, taps, stride, 1, outputs, o, bias, shift);
  else depthwise_rows(inputs, weights, y0, y1, out_columns, taps, stride, 0, outputs, o, bias, shift);
}
static __attribute__((noinline)) void depthwise3(int worker, int i) { depthwise_part(worker, i, 3, 1); }
static __attribute__((noinline)) void depthwise5(int worker, int i) { depthwise_part(worker, i, 5, 1); }
static __attribute__((noinline)) void depthwise7(int worker, int i) { depthwise_part(worker, i, 7, 1); }
static __attribute__((noinline)) void strided3(int worker, int i) { depthwise_part(worker, i, 3, 2); }
static __attribute__((noinline)) void strided5(int worker, int i) { depthwise_part(worker, i, 5, 2); }
static __attribute__((noinline)) void strided7(int worker, int i) { depthwise_part(worker, i, 7, 2); }
static void dw_params(int outputs, int taps) { job.channels = local(outputs * 3, 0); job.weights = local(outputs * taps * (taps + 1), outputs * 3); }
static void dw_filter(const V *in, V *out, int height, int width, int channel_tiles, int times, int taps, int stride) {
  job.in = in; job.out = out; job.height = height; job.width = width; job.channel_tiles = channel_tiles; job.times = times;
  static const Work parts[2][3] = {{depthwise3, depthwise5, depthwise7}, {strided3, strided5, strided7}};
  together(parts[stride - 1][taps / 2 - 1], 2 * channel_tiles * times);
}
static void dw(const V *in, V *out, int height, int width, int channel_tiles, int times, int taps, int stride) {
  dw_params(channel_tiles * times, taps);
  dw_filter(in, out, height, width, channel_tiles, times, taps, stride);
}

// One output row of the first 3x3 convolution: 4 tiles of 32 sites, 8 x 32 inputs (216 used), k = channel * 9 + dy * 3 + dx. Code = pixel << 8.
// Outside of the image the pixel is 127.5.
static V above[8], left[8];
static __attribute__((noinline)) void columns3x3(const uint8_t *const planes[24], int y, V *out, int worker) {
  static V buffers[WORKERS][256 + 64];      // DSP threads have small stacks
  V *rows = buffers[worker];
  const V none = Q6_V_vzero(), outside = Q6_Vb_vsplat_R(127);
  for (int c = 0; c < 24; c++) for (int dy = 0; dy < 3; dy++) {
    const int iy = 2 * y + dy - 1;
    V *k = rows + c * 9 + dy * 3;
    if (iy < 0) { k[0] = k[1] = k[2] = outside; continue; }
    const V *line = (const V *)(planes[c] + iy * 256);
    V even = Q6_Vb_vpacke_VhVh(line[1], line[0]), odd = Q6_Vb_vpacko_VhVh(line[1], line[0]);
    k[0] = Q6_V_vlalign_VVR(odd, outside, 1); k[1] = even; k[2] = odd;
  }
  for (int i = 216; i < 256; i++) rows[i] = none;
  for (int t = 0; t < 8; t++) {
    // Transpose 32 inputs x 128 sites. Never use memcpy here: scalar reads of data that HVX wrote are slow.
    V *first_half = rows + 256, *second_half = first_half + 32;
    const V *a = rows + t * 32;
    V *b = first_half;
    for (int stage = 0; stage < 5; stage++) {
      for (int i = 0; i < 16; i++) { VV w = Q6_W_vshuff_VVR(a[i + 16], a[i], -1); b[2 * i] = Q6_V_lo_W(w); b[2 * i + 1] = Q6_V_hi_W(w); }
      a = b; b = b == first_half ? second_half : first_half;
    }
    // a[v] holds sites 4v..4v+3, 32 inputs each. Make halfwords [k][site pair] with the pixel in the high byte.
    for (int v = 0; v < 32; v++) {
      VV w = Q6_W_vshuff_VVR(Q6_V_vror_VR(a[v], 32), a[v], -1);     // bytes: k of site n and k of site n+1
      V first = Q6_V_lo_W(w), second = Q6_V_hi_W(w);
      out[(v / 8 * 8 + t) * 16 + v % 8 * 2] = Q6_V_lo_W(Q6_W_vshuff_VVR(first, none, -1));
      out[(v / 8 * 8 + t) * 16 + v % 8 * 2 + 1] = Q6_V_lo_W(Q6_W_vshuff_VVR(second, none, -1));
    }
  }
  // The pad code is 0x7f80: add the low byte. Above the image it applies to dy = 0, and left of it to dx = 0 at site 0.
  for (int t = 0; t < 8; t++) {
    if (y == 0) for (int v = 0; v < 64; v++) out[(v / 16 * 8 + t) * 16 + v % 16] = Q6_V_vor_VV(out[(v / 16 * 8 + t) * 16 + v % 16], above[t]);
    out[t * 16] = Q6_V_vor_VV(out[t * 16], left[t]);
  }
}
static void pad_masks(void) {
  for (int k = 0; k < 216; k++) {
    uint16_t *a = (uint16_t *)(above + k / 32) + k % 32 * 2, *l = (uint16_t *)(left + k / 32) + k % 32 * 2;
    if (k % 9 < 3) a[0] = a[1] = 0x80;
    if (k % 3 == 0) l[0] = 0x80;
  }
}

// The first layer: 64 rows, each with 64 KB of columns. Three slots: one below the images, two above them.
enum { STEM_ROWS = 64, STEM_SLOTS = 3 };
static struct { const uint8_t *const *images; const uint8_t *planes[24]; V *slot[STEM_SLOTS]; int next, used, ready[STEM_ROWS]; } stem;
static void copy_plane(int worker, int i) { load((V *)stem.planes[i], (const V *)stem.images[i], 256); (void)worker; }
static int claim_row(void) {                   // the next row if its slot is free, or -1
  for (int r = LOAD(stem.next); r < STEM_ROWS && r < LOAD(stem.used) + STEM_SLOTS;)
    if (__atomic_compare_exchange_n(&stem.next, &r, r + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return r;
  return -1;
}
static void build_row(int worker, int r) {
  columns3x3(stem.planes, r, stem.slot[r % STEM_SLOTS], worker);
  __asm__ volatile("{ syncht }" : : : "memory");
  __atomic_store_n(&stem.ready[r], 1, __ATOMIC_RELEASE);
}
static void stem_part(int worker, int index) {   // the other thread: columns until all rows are taken
  (void)index;
  while (LOAD(stem.next) < STEM_ROWS) {
    const int r = claim_row();
    if (r >= 0) build_row(worker, r); else __asm__ volatile("{ pause(#8) }");
  }
}

static Handle clock0; static unsigned *timing; static int timed;
static void mark(void) { __asm__ volatile("{ syncht }"); if (timing && timed < 96) timing[timed++] = HAP_perf_get_time_us() - clock0; }

// stop: return the tensor after this many steps, for tests. Returns its address and size.
static __attribute__((noinline)) V *vision(const uint8_t *const planes[24], int stop, int *vectors) {
  int step = 0;
#define STEP(tensor, count) do { mark(); if (++step == stop) { ws_drain(); *vectors = (count); return tensor; } } while (0)
// A pointwise layer and its gelu: two steps. A test that stops between them gets the separate layers.
#define PW_GELU(in, out, tiles, in_tiles, out_tiles, count) do { \
    if (stop) { spw(in, 0, out, tiles, in_tiles, out_tiles); STEP(out, count); activate(out, tiles, out_tiles); STEP(out, count); } \
    else { spw_gelu(in, out, tiles, in_tiles, out_tiles); STEP(out, count); STEP(out, count); } } while (0)
  cursor = S.vision;
  { const V *t = section(3); static V copy[3]; for (int i = 0; i < 3; i++) copy[i] = t[i]; table = copy; }
  // Stem. The first layer has 64 x 128 sites. Its output needs 1 MB.
  V *x = S.vtcm;
  V *columns = x + 8192;
  scratch = columns + 4 * 8 * 16;
  { const V *bias = section(2 * 4), *w = section(8 * 2 * 16);
    V *wv = scratch + LOW + 128, *bv = wv + 8 * 2 * 16;
    if (!ws.planning) {
    load(wv, w, 8 * 2 * 16); load(bv, bias, 8);
    // Each output row reads 72 image rows. Copy the images to VTCM first.
    for (int i = 0; i < 24; i++) stem.planes[i] = (const uint8_t *)(S.vtcm + 9216 + i * 256);
    stem.images = planes;
    together(copy_plane, 24);
    // Both threads make the columns of the next rows. The main thread runs the matrix engine on each row in order.
    stem.slot[0] = columns; stem.slot[1] = S.vtcm + 15360; stem.slot[2] = S.vtcm + 15872;
    stem.next = stem.used = 0; for (int y = 0; y < STEM_ROWS; y++) stem.ready[y] = 0;
    start(stem_part);
    for (int y = 0; y < STEM_ROWS; y++) {
      while (!LOAD(stem.ready[y])) {
        const int r = claim_row();
        if (r >= 0) build_row(0, r); else __asm__ volatile("{ pause(#8) }");
      }
      pointwise(stem.slot[y % STEM_SLOTS], (const uint8_t *)wv, (const uint32_t *)bv, 0, x + y * 4 * 2 * 16, scratch, 4, 8, 2);
      __asm__ volatile("{ syncht }" : : : "memory");
      __atomic_store_n(&stem.used, y + 1, __ATOMIC_RELEASE);      // the slot of this row is free
    }
    settle(); } }
  // The images are free now. The weight stream starts above the parameters of the first stage.
  scratch = x + 12288; weights = scratch + SCRATCH;
  ws.queued = ws.used = ws.slots = 0; ws.tail = 0;
  ws_grow(weights + 59 * 2);
  STEP(x, 8192); activate(x, 256, 2); STEP(x, 8192);
  V *a = x + 8192, *b = a + 2048;
  dw(x, a, 64, 128, 2, 1, 3, 2); STEP(a, 2048); activate(a, 64, 2); STEP(a, 2048);
  PW_GELU(a, b, 64, 2, 2, 2048);
  if (!ws.planning) for (int i = 0; i < 2048; i++) S.vtcm[i] = b[i];
  // Stages: x, skip, wide: one tensor each. hidden: three times the channels.
  int height = 32, width = 64, channels = 2;
  static const int blocks[4] = {2, 2, 6, 2};
  for (int s = 0; s < 4; s++) {
    int tensor = height * width * channels / 2;
    V *skip = S.vtcm + tensor, *wide_ = skip + tensor, *hidden = wide_ + tensor;
    scratch = hidden + 3 * tensor; weights = scratch + SCRATCH;
    ws_grow(weights + 59 * channels);             // the largest parameters of this stage: a 7 x 7 filter
    x = S.vtcm;
    if (s) {
      // The previous stage left its output (twice the size) at the bottom.
      V *out = S.vtcm + 4 * tensor; scratch = out + 2 * tensor; weights = scratch + SCRATCH;
      dw(x, out, height * 2, width * 2, channels / 2, 2, 7, 2); STEP(out, tensor);
      PW_GELU(out, x, height * width / 32, channels, channels, tensor);
      scratch = hidden + 3 * tensor; weights = scratch + SCRATCH;
    }
    const int tiles = height * width / 32;
    for (int i = 0; i < blocks[s]; i++) {
      dw(x, skip, height, width, channels, 1, 3, 1); STEP(skip, tensor);
      dw(skip, wide_, height, width, channels, 1, 7, 1); STEP(wide_, tensor);
      PW_GELU(wide_, hidden, tiles, channels, channels * 3, 3 * tensor);
      spw(hidden, skip, x, tiles, channels * 3, channels); STEP(x, tensor);
    }
    height /= 2; width /= 2; channels *= 2;
  }
  // 1024 channels on 4 x 8 sites, in the part of VTCM that the weight stream of the policy does not use. The vision stream is complete.
  V *last = S.vtcm + 15360;
  dw(x, last, 4, 8, 16, 2, 3, 1); STEP(last, 512);
  *vectors = 512;
  return last;
}

#include "monitoring.h"

static int prepare(void) {                              // all parts of the model are in memory
  const uint32_t *h = (const uint32_t *)S.model;
  if (h[0] != 0x314e5848) return 6;
  uint8_t *p = S.model + 128;
  S.vision = p; p += h[1];
  const V *c = (const V *)p; gelu_erf = c; gelu_tanh = c + 4; silu = c + 8; logistic = c + 12; p += h[2];
  S.params = (const float *)p; S.param_bytes = h[3]; p += h[3];
  for (int i = 0; i < 16; i++) { ((V *)empty_off)[i] = ((V *)p)[i]; ((V *)empty_on)[i] = ((V *)p)[16 + i]; }
  p += h[4];
  S.sizes = (const uint32_t *)p; S.count = h[5]; p += h[6];
  S.chunks = p;
  // DMA reads DDR behind the caches.
  for (uint8_t *q = p; q < S.model + S.size; q += 32) __asm__ volatile("dccleaninva(%0)" : : "r"(q) : "memory");
  for (uint8_t *q = S.vision; q < S.vision + h[1]; q += 32) __asm__ volatile("dccleaninva(%0)" : : "r"(q) : "memory");
  // Find the chunks of the vision weight stream.
  int vectors; timing = 0; ws.count = 0; ws.planning = 1;
  vision(0, 0, &vectors);
  ws.planning = 0;
  if (ws.count == WCHUNKS) return 8;
  for (int i = 0; i < 5; i++) if (!(S.frames[i] = memalign(4096, CAMERA))) return 4;
  pad_masks();
  return 0;
}
static void close_engine(void) {
#ifdef SHARED
  S.grant = 0; return;
#endif
  if (S.grant) HAP_compute_res_release(S.grant);
  if (S.power) { HAP_power_destroy(S.power); HAP_utils_destroy_context(S.power); }
  S.grant = 0; S.power = 0;
}
static void clear(void) { reset_history(); S.at = 0; for (int i = 0; i < 5; i++) for (int j = 0; j < CAMERA / 128; j++) ((V *)S.frames[i])[j] = Q6_V_vzero(); }
static __attribute__((noinline)) int invoke(unsigned sc, Arg *a) {
  const unsigned method = (sc >> 24) & 31, ins = (sc >> 16) & 255, outs = (sc >> 8) & 255;
  if (method == 0) { if (outs && a && a[ins].b.n >= 8) *(Handle *)a[ins].b.p = 1; return 0; }
  if (method == 1) {
    close_engine();
    for (int i = 0; i < 5; i++) free(S.frames[i]);
    free(S.model); memset(&S, 0, sizeof(S)); free(D.model); memset(&D, 0, sizeof(D)); return 0;
  }
  if (method == 2) {                                   // load a part of the model: {size, offset}, bytes
    const unsigned *p = a[0].b.p;
    if (!S.model) { if (!(S.model = memalign(4096, p[0]))) return 4; S.size = p[0]; }
    memcpy(S.model + p[1], a[1].b.p, a[1].b.n); S.loaded += a[1].b.n;
    return S.loaded < S.size ? 0 : prepare();
  }
  if (method == 4 && S.frames[4]) {                 // start: reserve the engine, and empty the histories
    int rc = S.grant ? 0 : open_engine();
    if (rc) close_engine(); else clear();
    return rc;
  }
  if (method == 5) { close_engine(); return 0; }       // stop: release the engine and its clocks
  if (method == 6) {                                   // load a part of the driver monitoring model
    const unsigned *p = a[0].b.p;
    if (!D.model) { if (!(D.model = memalign(4096, p[0]))) return 4; D.size = p[0]; }
    memcpy(D.model + p[1], a[1].b.p, a[1].b.n); D.loaded += a[1].b.n;
    return D.loaded < D.size ? 0 : prepare_monitoring();
  }
  if (method == 7) return S.grant ? 0 : open_engine();    // reserve the engine, and keep the histories
  if (method == 8 && S.grant && D.chunks) return run_monitoring(a);
  if (method == 3 && S.grant) {                        // run: {stop, desire[8], traffic[2], action_t[2]}, new images -> outputs or a tensor, times
    const int stop = *(int *)a[0].b.p; const float *controls = (const float *)a[0].b.p + 1;
    // The model sees each camera now and four frames ago: 2 x {old, new} x 6 planes.
    uint8_t *now = S.frames[S.at]; const uint8_t *old = S.frames[(S.at + 1) % 5], *planes[24]; int vectors = 0;
    load((V *)now, a[1].b.p, CAMERA / 128);
    for (int i = 0; i < 24; i++) planes[i] = (i / 6 & 1 ? now : old) + (i / 12 * 6 + i % 6) * 32768;
    timing = a[3].b.p; timed = 0;
    HAP_compute_res_hmx_lock(S.grant);
    clock0 = HAP_perf_get_time_us();
    team_start();
    V *r = vision(planes, stop, &vectors);
    if (!stop) {
      params = S.params; engine = S.vtcm + 12288 + 1024; stream.vtcm = (uint8_t *)S.vtcm; prefetch(params, S.param_bytes);
      stream_start(S.chunks, S.sizes, S.count);
      vision_head(r); mark();
      policy(controls, controls + 8, controls + 10); mark();
      r = (V *)result; vectors = OUTPUTS * 4 / 128 + 1; S.at = (S.at + 1) % 5;
    }
    team_stop(); mark();
    HAP_compute_res_hmx_unlock(S.grant);
    const unsigned n = vectors * 128 < a[2].b.n ? vectors * 128 : a[2].b.n; memcpy(a[2].b.p, r, n);
    return stop || stream.used == stream.count ? 0 : 5;
  }
  return 0x8000040e;
}

#ifdef SHARED
int small_invoke(unsigned sc, Arg *a) { return invoke(sc, a); }
#else
// The compiler can use vector instructions in every function. Lock the vector unit before any of them runs.
__attribute__((noinline)) int model_invoke(Handle h, unsigned sc, Arg *a) {
  (void)h;
  int rc = qurt_hvx_lock(1);
  if (!rc) { rc = invoke(sc, a); qurt_hvx_unlock(); }
  return rc;
}
#endif
