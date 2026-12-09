// Single-precision vector code, the weight stream, and matrix products on HMX for the policy networks.
#pragma once
#include "kernels.h"
static inline int bits(float x) { union { float f; int i; } u = {.f = x}; return u.i; }
static inline float real(int x) { union { int i; float f; } u = {.i = x}; return u.f; }
#define F(x) Q6_V_vsplat_R(bits(x))
#define SF Q6_Vsf_equals_Vqf32
static inline V mulf(V a, V b) { return SF(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
static inline V addf(V a, V b) { return SF(Q6_Vqf32_vadd_VsfVsf(a, b)); }
static inline V subf(V a, V b) { return SF(Q6_Vqf32_vsub_VsfVsf(a, b)); }
static inline V maddf(V a, V b, V c) { return SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a, b), c)); }   // a * b + c
// 1.5 * 2^23 puts an integer below 2^22 in the low mantissa bits.
#define MAGIC 12582912.0f
static inline V to_float(V i) { return subf(Q6_Vw_vadd_VwVw(i, F(MAGIC)), F(MAGIC)); }
// Reductions leave their result in all 32 lanes. Moving a value from a vector to a scalar register stops the core for a long time.
static inline V lanes_sum(V q) {                         // qf32 lanes
  for (int r = 64; r >= 4; r >>= 1) q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, r));
  return SF(q);
}
static inline V peak(const V *x, int n) {                // the largest magnitude
  V m = Q6_V_vzero(); const V mask = Q6_V_vsplat_R(0x7fffffff);
  for (int i = 0; i < n; i++) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(x[i], mask));
  for (int r = 64; r >= 4; r >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, r));
  return m;
}
// 1 / x and 1 / sqrt(x) of positive normal numbers: Newton steps from a guess in the bits, to the precision of single floats
static inline V reciprocal(V x) {
  V y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), x);
  for (int i = 0; i < 3; i++) y = mulf(y, subf(F(2.0f), mulf(x, y)));
  return y;
}
static inline V inverse_root(V x) {
  V y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f3759df), Q6_Vw_vasr_VwR(x, 1));
  const V half = mulf(x, F(0.5f));
  for (int i = 0; i < 3; i++) y = mulf(y, subf(F(1.5f), mulf(half, mulf(y, y))));
  return y;
}
// e^x for x <= 0: 2^n * 2^f with |f| <= 1/2 as a polynomial
static inline V exponential(V x) {
  const V t = Q6_Vsf_vmax_VsfVsf(mulf(x, F(1.44269504f)), F(-125.0f));
  const V n = Q6_Vw_vsub_VwVw(addf(t, F(MAGIC)), F(MAGIC)), f = subf(t, subf(Q6_Vw_vadd_VwVw(n, F(MAGIC)), F(MAGIC)));
  static const float c[7] = {1.0f, 0.693147181f, 0.240226507f, 0.0555041087f, 0.00961812911f, 0.00133335581f, 0.000154035304f};
  V p = F(c[6]);
  for (int i = 5; i >= 0; i--) p = maddf(p, f, F(c[i]));
  return Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(n, 23));
}

// ***** smooth functions *****
// table: 64 quadratic segments of a decaying function of |x| up to `range`. vectors: c0, c1, c2 (vlut16 order), then {range, unit}.
// Curve reads the table once: a scalar read after vector stores waits for them.
typedef struct { V c[3], limit, scale, unit; } Curve;
static inline Curve curve_of(const V *t) {
  const float range = ((const float *)(t + 3))[0], unit = ((const float *)(t + 3))[1];
  return (Curve){{t[0], t[1], t[2]}, F(range * 0.99999f), F(64.0f / range), F(unit)};
}
static inline V curve(V a, const Curve *k) {
  V u = mulf(Q6_Vw_vmin_VwVw(a, k->limit), k->scale);
  V n = Q6_Vw_vsub_VwVw(addf(subf(u, F(0.5f)), F(MAGIC)), F(MAGIC));              // floor, or one less at an integer
  n = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(n, Q6_V_vzero()), Q6_V_vsplat_R(63));
  V f = subf(u, to_float(n)), index = Q6_V_vor_VV(n, Q6_V_vsplat_R(0xffffff00));
  V c[3];
  for (int i = 0; i < 3; i++) {
    VV r = Q6_Wh_vlut16_VbVhR(index, k->c[i], 0);
    r = Q6_Wh_vlut16or_WhVbVhR(r, index, k->c[i], 1); r = Q6_Wh_vlut16or_WhVbVhR(r, index, k->c[i], 2); r = Q6_Wh_vlut16or_WhVbVhR(r, index, k->c[i], 3);
    c[i] = to_float(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(r), 16), 16));
  }
  return mulf(maddf(maddf(c[2], f, c[1]), f, c[0]), k->unit);
}
#define ABS(x) Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff))
#define POSITIVE(x) Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), Q6_V_vzero(), x)
// gelu and silu: max(x, 0) - h(|x|)
static __attribute__((noinline)) void rectify(V *x, int n, const V *t) {
  const Curve k = curve_of(t);
  for (int i = 0; i < n; i++) x[i] = subf(POSITIVE(x[i]), curve(ABS(x[i]), &k));
}
static __attribute__((noinline)) void sigmoid(V *x, int n, const V *t) {
  const Curve k = curve_of(t);
  for (int i = 0; i < n; i++) { V c = curve(ABS(x[i]), &k); x[i] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x[i]), c, subf(F(1.0f), c)); }
}
// Layer normalization of rows of n vectors. p: n weights, then n biases.
static __attribute__((noinline)) void normalize(const V *x, V *y, int rows, int n, const V *p) {
  const V inverse = F(1.0f / (n * 32));
  for (int r = 0; r < rows; r++, x += n, y += n) {
    V s = Q6_V_vzero(); for (int i = 0; i < n; i++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, x[i]);
    const V mean = mulf(lanes_sum(s), inverse);
    s = Q6_V_vzero(); for (int i = 0; i < n; i++) { V d = subf(x[i], mean); s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_Vqf32_vmpy_VsfVsf(d, d)); }
    const V scale = inverse_root(maddf(lanes_sum(s), inverse, F(1e-5f)));
    for (int i = 0; i < n; i++) y[i] = maddf(mulf(subf(x[i], mean), scale), p[i], p[n + i]);
  }
}

// ***** weight stream *****
// The weights of one frame are a fixed sequence of chunks. DMA copies them from DDR to three VTCM slots while HMX works.
enum { SLOT = 512 << 10, SLOTS = 3 };
typedef struct { uint32_t next, control, src, dst; } Dma;
static struct { const uint8_t *base; const uint32_t *sizes; int count, queued, used, offset; uint8_t *vtcm; Dma d[SLOTS + 1] __attribute__((aligned(64))); Dma *tail; } stream;
static void queue_chunk(void) {
  if (stream.queued == stream.count) return;
  const int i = stream.queued++;
  volatile Dma *d = &stream.d[i % (SLOTS + 1)];
  d->next = 0; d->control = stream.sizes[i] | 1u << 29; d->src = (uint32_t)(uintptr_t)(stream.base + stream.offset); d->dst = (uint32_t)(uintptr_t)(stream.vtcm + i % SLOTS * SLOT);
  stream.offset += stream.sizes[i];
  __asm__ volatile("{ release(%0):st }" : : "r"(d) : "memory");
  if (i == 0) __asm__ volatile("dmstart(%0)" : : "r"(d) : "memory");
  else __asm__ volatile("dmlink(%0,%1)" : : "r"(stream.tail), "r"(d) : "memory");
  stream.tail = (Dma *)d;
}
static void stream_start(const uint8_t *base, const uint32_t *sizes, int count) {
  stream.base = base; stream.sizes = sizes; stream.count = count; stream.queued = stream.used = stream.offset = 0;
  for (int i = 0; i < SLOTS; i++) queue_chunk();
}
static uint8_t *wait_chunk(void) {
  volatile Dma *d = &stream.d[stream.used % (SLOTS + 1)];
  unsigned s;
  while (!(d->control >> 31)) __asm__ volatile("%0=dmpoll" : "=r"(s) : : "memory");
  return stream.vtcm + stream.used % SLOTS * SLOT;
}
static void free_chunk(void) { stream.used++; queue_chunk(); }

// ***** matrix product *****
// Output codes of one tile: the exact sum for the high weight bytes (coarse and fine store), and the sum for the low bytes.
static inline __attribute__((always_inline)) void hmx_sums(const void *act, const uint8_t *weight, uint8_t *out, const uint8_t *bias, unsigned limit, int plane) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight; register void *r2 __asm__("r2") = out;
  register const void *r3 __asm__("r3") = bias; register unsigned r4 __asm__("r4") = limit; register unsigned r8 __asm__("r8") = limit / 2;
  register const void *r5 __asm__("r5") = bias + 256; register void *r7 __asm__("r7") = out + 2048;
  __asm__ volatile(".word 0x9203c3fe\n"               /* { bias=mxmem2(r3) } */
                   ".word 0x78004006, 0xa6e0c011\n"   /* { r6=#0; mxclracc } */
                   ".word 0x920044e0, 0x9201e8e0\n"   /* { activation.ub=mxmem(r0,r4):deep; weight.b=mxmem(r1,r8) } */
                   ".word 0xa6e2e60e\n"               /* { mxmem(r2,r6):after:retain:sat.uh=acc:2x1 } */
                   ".word 0x9205c3fe\n"               /* { bias=mxmem2(r5) } */
                   ".word 0xa6e7e60b\n"               /* { mxmem(r7,r6):after.uh=acc:2x1 } */
                   : : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7), "r"(r8) : "r6", "memory");
  register const void *l1 __asm__("r1") = weight + plane; register void *l2 __asm__("r2") = out + 4096; register const void *l3 __asm__("r3") = bias + 512;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n.word 0xa6e2e60a\n"
                   : : "r"(r0), "r"(l1), "r"(l2), "r"(l3), "r"(r4), "r"(r8) : "r6", "memory");
}
// The same for 8-bit weights: one pass, coarse and fine store
static inline __attribute__((always_inline)) void hmx_sums8(const void *act, const uint8_t *weight, uint8_t *out, const uint8_t *bias, unsigned limit) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight; register void *r2 __asm__("r2") = out;
  register const void *r3 __asm__("r3") = bias; register unsigned r4 __asm__("r4") = limit; register unsigned r8 __asm__("r8") = limit / 2;
  register const void *r5 __asm__("r5") = bias + 256; register void *r7 __asm__("r7") = out + 2048;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n.word 0xa6e2e60e\n.word 0x9205c3fe\n.word 0xa6e7e60b\n"
                   : : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7), "r"(r8) : "r6", "memory");
}
// Parameters in execution order, outside of the weight stream. They leave the cache between frames: prefetch them, or each read waits for DDR.
static const float *params;
static void prefetch(const void *p, unsigned bytes) { Q6_l2fetch_AP((void *)p, ((uint64_t)128 << 32) | (128u << 16) | (bytes / 128 < 65535 ? bytes / 128 : 65535)); }
static const V *take_params(int floats) { const V *p = (const V *)params; params += floats; return p; }
static V *engine;        // VTCM: 80 KB for the input tiles, then two sets of 6 KB for the output tiles
// out[rows][outputs] = in[rows][inputs] * weights + bias. inputs is a multiple of 64 and outputs of 32. Each row has its own input scale.
// The parameters say whether the weights have 16 bits (two planes) or 8 bits (one plane).
static __attribute__((noinline)) void matrix(const float *in, float *out, int rows, int inputs, int outputs) {
  const int planes = (int)((const float *)take_params(32))[0];
  const int kt = inputs / 32, nt = outputs / 32, per_chunk = SLOT / (kt * 1024 * planes + 1024);
  const V sign = SIGN, magic = F(MAGIC);
  static V step[34];
  for (int r = 0; r < rows; r += 2) {
    const V *a = (const V *)(in + r * inputs), *b = (const V *)(in + (r + 1) * inputs);
    // The sums have rounding errors. A row of zeros needs a small step too.
    const V pa = Q6_Vw_vmax_VwVw(peak(a, kt), F(1e-12f)), pb = r + 1 < rows ? Q6_Vw_vmax_VwVw(peak(b, kt), F(1e-12f)) : F(1e-12f);
    step[r] = mulf(pa, F(1.0f / 32767)); step[r + 1] = mulf(pb, F(1.0f / 32767));
    const V ia = mulf(reciprocal(pa), F(32767.0f)), ib = mulf(reciprocal(pb), F(32767.0f));
    for (int k = 0; k < kt; k++) {
      V x = maddf(a[k], ia, magic), y = r + 1 < rows ? maddf(b[k], ib, magic) : magic;
      engine[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(y, x), sign);
    }
  }
  // Two sets of output tiles: HMX works on tile n while the vector unit converts tile n - 1
  uint8_t *const tiles = (uint8_t *)(engine + 640);
  const V high = Q6_V_vsplat_R(0xffff), half = Q6_V_vsplat_R(32768);
  for (int first = 0; first < nt; first += per_chunk) {
    const int count = nt - first < per_chunk ? nt - first : per_chunk;
    const uint8_t *w = wait_chunk(), *words = w + count * kt * 1024 * planes;
    for (int n = 0; n <= count; n++) {
      if (n < count) {
        uint8_t *set = tiles + (n & 1) * 6144;
        if (planes == 2) hmx_sums(engine, w + n * kt * 2048, set, words + n * 1024, kt * 2048 - 1, kt * 1024);
        else hmx_sums8(engine, w + n * kt * 1024, set, words + n * 1024, kt * 2048 - 1);
      }
      if (!n) continue;
      const uint8_t *t = words + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;    // three sets of bias words, output scales, biases
      const V scale = ((const V *)t)[6], bias = ((const V *)t)[7];
      for (int r = 0; r < rows; r++) {
        const V C = ((volatile V *)set)[r / 2], N = ((volatile V *)set)[16 + r / 2], L = ((volatile V *)set)[32 + r / 2];
        V c = r & 1 ? Q6_Vuw_vlsr_VuwR(C, 16) : Q6_V_vand_VV(C, high), f = r & 1 ? Q6_Vuw_vlsr_VuwR(N, 16) : Q6_V_vand_VV(N, high), l = r & 1 ? Q6_Vuw_vlsr_VuwR(L, 16) : Q6_V_vand_VV(L, high);
        // coarse = (t + 2^24) >> 9, fine = t mod 2^16, low = (t + 2^20) >> 5
        V k = Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(c, 9), Q6_V_vsplat_R(1 << 24)), f);
        V th = Q6_Vw_vadd_VwVw(f, Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(k, half), 16), 16));
        V tl = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(l, 5), Q6_V_vsplat_R((1 << 20) - 16 - 128));      // + half of the steps that HMX drops
        V sum = planes == 2 ? maddf(to_float(th), F(256.0f), to_float(tl)) : maddf(to_float(th), F(256.0f), F(128.0f));
        ((V *)(out + r * outputs))[first + n - 1] = maddf(mulf(sum, scale), step[r], bias);
      }
    }
    free_chunk();
  }
}
