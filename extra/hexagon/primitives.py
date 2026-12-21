# Reusable Hexagon v68 C primitives (HVX vector math, LUT activations, HMX encodings, non-coherent 1<<29 user DMA).
from __future__ import annotations

HVX_FLOAT_C = r"""
typedef HVX_Vector V;
typedef HVX_VectorPair VV;
#define SIGN Q6_Vh_vsplat_R(0x80008000)
#define EVEN(n) (((n) + 1) & ~1)
#define MAGIC 12582912.0f
#define SF Q6_Vsf_equals_Vqf32

static inline int tg_bits(float x) { union { float f; int i; } u = {.f = x}; return u.i; }
#define F(x) Q6_V_vsplat_R(tg_bits(x))
static inline V mulf(V a, V b) { return SF(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
static inline V addf(V a, V b) { return SF(Q6_Vqf32_vadd_VsfVsf(a, b)); }
static inline V subf(V a, V b) { return SF(Q6_Vqf32_vsub_VsfVsf(a, b)); }
static inline V maddf(V a, V b, V c) { return SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a, b), c)); }
static inline V to_float(V i) { return subf(Q6_Vw_vadd_VwVw(i, F(MAGIC)), F(MAGIC)); }

static inline VV lut64(V index, V table) {
  VV r = Q6_Wh_vlut16_VbVhR(index, table, 0);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 1);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 2);
  return Q6_Wh_vlut16or_WhVbVhR(r, index, table, 3);
}
static inline V whole_to_float(V i) {
  const V a = Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(i), Q6_V_vsplat_R(1)), n = Q6_Vuw_vcl0_Vuw(a), m = Q6_Vw_vasl_VwVw(a, n);
  return Q6_V_vor_VV(Q6_V_vand_VV(i, Q6_V_vsplat_R(0x80000000)),
                     Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(158), n), 23),
                                     Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m, 8), Q6_V_vsplat_R(0x7fffff))));
}
static inline V peak_vec(const V *x, int n) {
  V m = Q6_V_vzero(); const V mask = Q6_V_vsplat_R(0x7fffffff);
  for (int i = 0; i < n; i++) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(x[i], mask));
  for (int r = 64; r >= 4; r >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, r));
  return m;
}
static inline V reciprocal_vec(V x) {
  V y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), x);
  for (int i = 0; i < 3; i++) y = mulf(y, subf(F(2.0f), mulf(x, y)));
  return y;
}
static inline V roots_vec(V x) {
  V y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f375a86), Q6_Vuw_vlsr_VuwR(x, 1));
  const V h = mulf(x, F(0.5f));
  for (int i = 0; i < 2; i++) y = mulf(y, subf(F(1.5f), mulf(h, mulf(y, y))));
  return y;
}
static inline V nearest_codes(V x, float scale, int limit) {
  const V i = Q6_Vw_vsub_VwVw(maddf(x, F(scale), F(MAGIC)), F(MAGIC));
  return Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i, Q6_V_vsplat_R(limit)), Q6_V_vsplat_R(-limit));
}
static inline V pair_sums(V *a) {
  for (int n = 8; n; n >>= 1)
    for (int i = 0; i < n; i++) {
      const VV w = Q6_W_vshuff_VVR(a[i + n], a[i], -8);
      a[i] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w));
    }
  return a[0];
}
#define ABS_V(x) Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7fffffff))
#define POSITIVE_V(x) Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), Q6_V_vzero(), x)

typedef struct { V c[3], limit, scale, unit; } Curve;
static inline Curve curve_of(const V *t) {
  const float range = ((const float *)(t + 3))[0], unit = ((const float *)(t + 3))[1];
  return (Curve){{t[0], t[1], t[2]}, F(range * 0.99999f), F(64.0f / range), F(unit)};
}
static inline V eval_curve(V a, const Curve *k) {
  V u = mulf(Q6_Vw_vmin_VwVw(a, k->limit), k->scale);
  V n = Q6_Vw_vsub_VwVw(addf(subf(u, F(0.5f)), F(MAGIC)), F(MAGIC));
  n = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(n, Q6_V_vzero()), Q6_V_vsplat_R(63));
  V f = subf(u, to_float(n)), index = Q6_V_vor_VV(n, Q6_V_vsplat_R(0xffffff00));
  V c[3];
  for (int i = 0; i < 3; i++) {
    VV r = lut64(index, k->c[i]);
    c[i] = to_float(Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwR(Q6_V_lo_W(r), 16), 16));
  }
  return mulf(maddf(maddf(c[2], f, c[1]), f, c[0]), k->unit);
}
static inline void hvx_rectify_buf(const V *src, V *dst, int n, const V *t) {
  const Curve k = curve_of(t);
  for (int i = 0; i < n; i++) dst[i] = subf(POSITIVE_V(src[i]), eval_curve(ABS_V(src[i]), &k));
}
"""

DMA_HMX_C = HVX_FLOAT_C + r"""
/* Shared Hexagon v68 HMX encodings & non-coherent (1<<29) user DMA helpers */
static inline __attribute__((always_inline)) void hmx_bias(const void *bias) {
  register const void *r0 __asm__("r0") = bias;
  __asm__ volatile(".word 0x9200c3fe\n" :: "r"(r0) : "memory");
}
static inline __attribute__((always_inline)) void hmx_dot(const void *act, const void *weight, void *out, unsigned limit) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight;
  register void *r2 __asm__("r2") = out; register unsigned r3 __asm__("r3") = limit; register unsigned r4 __asm__("r4") = limit / 2;
  __asm__ volatile(".word 0x78004006, 0xa6e0c011\n.word 0x920043e0, 0x9201e4e0\n.word 0xa6e2e60a\n"
                   :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4) : "r6", "memory");
}
static inline __attribute__((always_inline)) void hmx_sums16(const void *act, const uint8_t *weight, uint8_t *out, const uint8_t *bias, unsigned limit, int plane) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight; register void *r2 __asm__("r2") = out;
  register const void *r3 __asm__("r3") = bias; register unsigned r4 __asm__("r4") = limit; register unsigned r8 __asm__("r8") = limit / 2;
  register const void *r5 __asm__("r5") = bias + 256; register void *r7 __asm__("r7") = out + 2048;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n"
                   ".word 0xa6e2e60e\n.word 0x9205c3fe\n.word 0xa6e7e60b\n"
                   :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7), "r"(r8) : "r6", "memory");
  register const void *l1 __asm__("r1") = weight + plane; register void *l2 __asm__("r2") = out + 4096; register const void *l3 __asm__("r3") = bias + 512;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n.word 0xa6e2e60a\n"
                   :: "r"(r0), "r"(l1), "r"(l2), "r"(l3), "r"(r4), "r"(r8) : "r6", "memory");
}
static inline __attribute__((always_inline)) void hmx_sums8(const void *act, const uint8_t *weight, uint8_t *out, const uint8_t *bias, unsigned limit) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight; register void *r2 __asm__("r2") = out;
  register const void *r3 __asm__("r3") = bias; register unsigned r4 __asm__("r4") = limit; register unsigned r8 __asm__("r8") = limit / 2;
  register const void *r5 __asm__("r5") = bias + 256; register void *r7 __asm__("r7") = out + 2048;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n"
                   ".word 0xa6e2e60e\n.word 0x9205c3fe\n.word 0xa6e7e60b\n"
                   :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7), "r"(r8) : "r6", "memory");
}
static inline void dma_start(volatile DspDmaDesc *d, const void *src, void *dst, uint32_t bytes) {
  d->next = 0; d->control = bytes | (1u << 29);
  d->src = (uint32_t)(uintptr_t)src; d->dst = (uint32_t)(uintptr_t)dst;
  __asm__ volatile("{ release(%0):st }" :: "r"(d) : "memory");
  __asm__ volatile("dmstart(%0)" :: "r"(d) : "memory");
}
static inline void dma_chain(volatile DspDmaDesc *prev, volatile DspDmaDesc *d, const void *src, void *dst, uint32_t bytes) {
  d->next = 0; d->control = bytes | (1u << 29);
  d->src = (uint32_t)(uintptr_t)src; d->dst = (uint32_t)(uintptr_t)dst;
  __asm__ volatile("{ release(%0):st }" :: "r"(d) : "memory");
  __asm__ volatile("dmlink(%0,%1)" :: "r"(prev), "r"(d) : "memory");
}
static inline void dma_wait(volatile DspDmaDesc *d) {
  unsigned st;
  while (!(d->control >> 31)) __asm__ volatile("%0=dmpoll" : "=r"(st) :: "memory");
}
static inline void dma_to_vtcm(const void *src, void *dst, uint32_t bytes) {
  if (!bytes) return;
  DspDmaDesc d __attribute__((aligned(64)));
  dma_start(&d, src, dst, bytes);
  dma_wait(&d);
}
"""

HMX_F32_C = DMA_HMX_C + r"""
/* Shared float32 HMX activation quantizer and 2/3-store tile unpacker */
static inline void hmx_f32_quant_rows(const float *in, V *engine, V *step, int rows, int inputs) {
  const int kt = inputs / 32;
  const V sign = SIGN, magic = F(MAGIC);
  for (int r = 0; r < rows; r += 2) {
    const V *a = (const V *)(in + r * inputs), *b = (const V *)(in + (r + 1) * inputs);
    const V pa = Q6_Vw_vmax_VwVw(peak_vec(a, kt), F(1e-12f));
    const V pb = r + 1 < rows ? Q6_Vw_vmax_VwVw(peak_vec(b, kt), F(1e-12f)) : F(1e-12f);
    step[r] = mulf(pa, F(1.0f / 32767.0f));
    step[r + 1] = mulf(pb, F(1.0f / 32767.0f));
    const V ia = mulf(reciprocal_vec(pa), F(32767.0f)), ib = mulf(reciprocal_vec(pb), F(32767.0f));
    for (int k = 0; k < kt; k++) {
      V x = maddf(a[k], ia, magic), y = r + 1 < rows ? maddf(b[k], ib, magic) : magic;
      engine[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(y, x), sign);
    }
  }
}
static inline V hmx_f32_unpack_row(const uint8_t *set, const uint8_t *words, V step, int r, int planes) {
  const V high = Q6_V_vsplat_R(0xffff), half = Q6_V_vsplat_R(32768);
  const V scale = ((const V *)words)[6], bias = ((const V *)words)[7];
  const V C = ((volatile V *)set)[r / 2], N = ((volatile V *)set)[16 + r / 2], L = ((volatile V *)set)[32 + r / 2];
  V c = r & 1 ? Q6_Vuw_vlsr_VuwR(C, 16) : Q6_V_vand_VV(C, high);
  V f = r & 1 ? Q6_Vuw_vlsr_VuwR(N, 16) : Q6_V_vand_VV(N, high);
  V l = r & 1 ? Q6_Vuw_vlsr_VuwR(L, 16) : Q6_V_vand_VV(L, high);
  V k = Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(c, 9), Q6_V_vsplat_R(1 << 24)), f);
  V th = Q6_Vw_vadd_VwVw(f, Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(k, half), 16), 16));
  V tl = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(l, 5), Q6_V_vsplat_R((1 << 20) - 16 - 128));
  V sum = planes == 2 ? maddf(to_float(th), F(256.0f), to_float(tl)) : maddf(to_float(th), F(256.0f), F(128.0f));
  return maddf(mulf(sum, scale), step, bias);
}
static inline void hmx_f32_run_chunk(const V *engine, uint8_t *tiles, const uint8_t *w, const V *step,
                                     float *out, int first, int count, int rows, int kt, int outputs, int planes) {
  const uint8_t *words = w + count * kt * 1024 * planes;
  for (int n = 0; n <= count; n++) {
    if (n < count) {
      uint8_t *set = tiles + (n & 1) * 6144;
      if (planes == 2) hmx_sums16(engine, w + n * kt * 2048, set, words + n * 1024, (unsigned)kt * 2048u - 1u, kt * 1024);
      else hmx_sums8(engine, w + n * kt * 1024, set, words + n * 1024, (unsigned)kt * 2048u - 1u);
    }
    if (!n) continue;
    const uint8_t *t = words + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;
    for (int r = 0; r < rows; r++) ((V *)(out + r * outputs))[first + n - 1] = hmx_f32_unpack_row(set, t, step[r], r, planes);
  }
}

/* Standalone HMX float32 matmul: out[rows, outputs] = in[rows, inputs] @ W^T + bias.
   Streams packed weight chunks from DDR into 3 x 512 KiB VTCM slots via non-coherent 1<<29 user DMA.
   Supports arbitrary rows >= 1: batches up to 64 rows share a single weight DMA pass when kt <= 48. */
static void hmx_linear_f32_run(DspCtx *ctx, const float *in, float *out, const uint8_t *w_base, const uint32_t *w_sizes,
                               int n_chunks, int rows, int inputs, int outputs, int planes) {
  enum { SLOT = 512 << 10, SLOTS = 3 };
  uint8_t *const vtcm = ctx->vtcm;
  const int kt = inputs / 32, nt = outputs / 32, per_chunk = SLOT / (kt * 1024 * planes + 1024);
  /* VTCM above 3 x 512 KiB = 1536 KiB has 512 KiB free: holds up to 2 x 32-row engine blocks (<= 192 KiB) + 12 KiB tiles */
  const int max_batch = (kt <= 48) ? 64 : 32;
  V *const engine = (V *)(vtcm + 12288 * 128);
  for (int batch0 = 0; batch0 < rows; batch0 += max_batch) {
    const int brows = rows - batch0 < max_batch ? rows - batch0 : max_batch;
    const int nblk = (brows + 31) / 32;
    V step[68];
    for (int b = 0; b < nblk; b++) {
      int rlen = brows - b * 32 < 32 ? brows - b * 32 : 32;
      hmx_f32_quant_rows(in + (batch0 + b * 32) * inputs, engine + b * kt * 16, step + b * 32, rlen, inputs);
    }
    uint8_t *const tiles = (uint8_t *)(engine + nblk * kt * 16);
    DspDmaDesc dm[SLOTS + 1] __attribute__((aligned(64)));
    DspDmaDesc *tail = 0;
    int queued = 0, used = 0, byte_off = 0;
    #define Q_NEXT() do { \
      if (queued < n_chunks) { \
        int qi = queued++; volatile DspDmaDesc *d = &dm[qi % (SLOTS + 1)]; \
        if (qi == 0) dma_start(d, w_base + byte_off, vtcm + (qi % SLOTS) * SLOT, w_sizes[qi]); \
        else dma_chain(tail, d, w_base + byte_off, vtcm + (qi % SLOTS) * SLOT, w_sizes[qi]); \
        byte_off += w_sizes[qi]; tail = (DspDmaDesc *)d; \
      } \
    } while (0)
    for (int i = 0; i < SLOTS; i++) Q_NEXT();
    for (int first = 0; first < nt; first += per_chunk) {
      const int count = nt - first < per_chunk ? nt - first : per_chunk;
      dma_wait(&dm[used % (SLOTS + 1)]);
      const uint8_t *w_slot = vtcm + (used % SLOTS) * SLOT;
      for (int b = 0; b < nblk; b++) {
        int rlen = brows - b * 32 < 32 ? brows - b * 32 : 32;
        hmx_f32_run_chunk(engine + b * kt * 16, tiles, w_slot, step + b * 32, out + (batch0 + b * 32) * outputs, first, count, rlen, kt, outputs, planes);
      }
      used++; Q_NEXT();
    }
    while (used < queued) { dma_wait(&dm[used % (SLOTS + 1)]); used++; }
    #undef Q_NEXT
  }
}
"""
