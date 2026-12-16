# Hexagon v68 custom kernels for the Big Driving ("Impala") model:
# ConvNeXt-XL vision backbone (3, 3, 27, 3) + dual 4-layer causal Temporal Transformers (with KV caching) + float32 Policy Heads.
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.primitives import HVX_FLOAT_C

BIG_STATE_BYTES = 17 * 1024 * 1024  # BigState struct + 5 camera frames + 2x129 history + 8-layer KV cache

# ***** Shared BigState layout & HMX/DMA stream primitives *****

BIG_STATE_C = HVX_FLOAT_C + r"""
enum {
  BIG_KB = 8, BIG_RING_B = 4, BIG_LOWS = 8,
  BIG_SLOT = 66 << 10, BIG_SLOTS = 5, BIG_RING = 16,
  BIG_FILTER = 30, BIG_SCRATCH = 128,
  BIG_FRAMES = 9, BIG_CT = 16, BIG_HEADS = 8, BIG_OLD = 8,
  BIG_KEYS = BIG_FRAMES * BIG_HEADS * 32,
  BIG_WORDS = BIG_HEADS * BIG_FRAMES * 2,
  BIG_VALUES = BIG_HEADS * 2 * 160,
  BIG_KEEP = BIG_KEYS + BIG_WORDS + BIG_VALUES,
  BIG_HISTORY = 129,
  BIG_CAMERA = 2 * 6 * 128 * 256,
  BIG_FEATURE = 512, BIG_OUTPUTS = 2066,
  BIG_KEPT = 48, BIG_WINDOW = 25 * 8
};

#define XOR Q6_V_vxor_VV
static inline V big_splat(int h) { return Q6_Vh_vsplat_R(h); }
static inline void big_fetch(const void *p, int bytes) {
  Q6_l2fetch_AP((void *)p, ((uint64_t)128 << 32) | (128u << 16) | (unsigned)((bytes + 127) / 128));
}
static inline V big_low_part(V d) { return Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(d, big_splat(128)), 8); }
static __attribute__((noinline)) void big_copy(V *restrict d, const V *restrict s, int n) {
  for (int i = 0; i < n; i++) d[i] = s[i];
}
static inline int big_nearest(float x, int limit) {
  int i;
  __asm__("%0=convert_sf2w(%1)" : "=r"(i) : "r"(x));
  return i > limit ? limit : i < -limit ? -limit : i;
}
static inline V big_nearest_codes(V x, float scale, int limit) {
  const V i = Q6_Vw_vsub_VwVw(maddf(x, F(scale), F(MAGIC)), F(MAGIC));
  return Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i, Q6_V_vsplat_R(limit)), Q6_V_vsplat_R(-limit));
}
static inline V big_pair_sums(V *a) {
  for (int n = 8; n; n >>= 1)
    for (int i = 0; i < n; i++) {
      const VV w = Q6_W_vshuff_VVR(a[i + n], a[i], -8);
      a[i] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w));
    }
  return a[0];
}
#define BIG_BOTH(w) ({ const VV u_ = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4); Q6_Vw_vadd_VwVw(Q6_V_lo_W(u_), Q6_V_hi_W(u_)); })
#define BIG_TRI(t) ((t) * ((t) + 1) / 2)

typedef struct {
  int shift, limit, size, spare[29];
  V scale, zero;
} BigGeluTile;

typedef struct {
  float inverse, eps, gain, offset;
  int shift;
  float center;
  int spare[26];
  V fi[];
} BigNormParams;

typedef struct {
  float eps, gain;
  int shift, spare[29];
  V f[2], b[2];
} BigHeadNorm;

typedef struct {
  int e, m, b, shift, spare[28];
  BigHeadNorm q, k;
} BigScoreParams;

typedef struct {
  const V *A, *a, *B;
  int inputs;
} BigEncoder;

typedef struct {
  DspDmaDesc d[BIG_RING] __attribute__((aligned(128)));
  uint8_t *place[BIG_RING];
  DspDmaDesc *tail;
  const uint8_t *base;
  const uint32_t *list;
  uint8_t *vtcm;
  int count, queued, used;
} BigStream;

typedef struct {
  V *kw, *vw, *bias;
  DspDmaDesc d __attribute__((aligned(64)));
} BigKvSet;

typedef struct {
  BigStream stream __attribute__((aligned(128)));
  struct { V *base, *x, *z, *h, *b, *fi; } M;
  struct {
    V *x, *n, *q, *k, *v, *kw, *vw, *p[2], *qe[2], *b, *h, *low;
    uint32_t *bias, *plain;
    V *summary, *exp_table, *gelu_lines;
  } A;
  BigKvSet sets[2] __attribute__((aligned(64)));
  V *scratch[2];
  volatile int busy[BIG_RING_B] __attribute__((aligned(64)));
  volatile int low_busy[BIG_LOWS] __attribute__((aligned(64)));
  const uint8_t *planes[24];
  const V *exp_lines, *gelu_curve, *silu_curve, *empty[2], *steps[3], *inverse_step[2];
  const float *head_cursor;
  BigEncoder encoder[2][3];
  V *history[2];
  V *known;
  uint8_t *frames[5];
  int now, at, known_for, encoded, guessed_once, next_kept, encoding_gid;
  V diagonal[16] __attribute__((aligned(128)));
  V features[256] __attribute__((aligned(128)));
  float mean[BIG_FEATURE] __attribute__((aligned(128)));
  float state_vec[2][BIG_FEATURE] __attribute__((aligned(128)));
  V encodings[2][BIG_FRAMES][BIG_CT] __attribute__((aligned(128)));
  V guessed[2][BIG_FRAMES][BIG_CT] __attribute__((aligned(128)));
  V others[2][BIG_CT] __attribute__((aligned(128)));
  struct {
    float x[BIG_WINDOW];
    V y[2][BIG_CT] __attribute__((aligned(128)));
    int valid;
  } kept[BIG_KEPT] __attribute__((aligned(128)));
  float seen[4];
  float desires[132][8];
  float later[132][8];
  float windows[BIG_FRAMES][BIG_WINDOW];
  float guess[BIG_FRAMES][BIG_WINDOW];
} BigState;

_Static_assert(sizeof(BigState) <= 524288, "BigState exceeds 512 KiB header region");

/* Per-.so current state pointer (set on main thread entry before posting workers inside that .so) */
static BigState *g_st;
static DspCtx *g_ctx;

/* Continuous 66 KiB non-coherent (1<<29) user DMA weight stream */
__attribute__((target("no-hvx")))
static inline void big_spin_pause(DspCtx *ctx, unsigned *spins) {
  __asm__ volatile("{ pause(#8) }");
  if (!(++(*spins) & 255u)) ctx->pause();
}
__attribute__((target("no-hvx")))
static inline void big_transfer(BigState *st, volatile DspDmaDesc *d, const void *src, void *dst, unsigned size) {
  d->next = 0;
  d->control = size | (1u << 29);
  d->src = (uint32_t)(uintptr_t)src;
  d->dst = (uint32_t)(uintptr_t)dst;
  __asm__ volatile("{ release(%0):st }" :: "r"(d) : "memory");
  if (!st->stream.tail) __asm__ volatile("dmstart(%0)" :: "r"(d) : "memory");
  else __asm__ volatile("dmlink(%0,%1)" :: "r"(st->stream.tail), "r"(d) : "memory");
  st->stream.tail = (DspDmaDesc *)d;
}
__attribute__((target("no-hvx")))
static inline void big_arrive(DspCtx *ctx, volatile DspDmaDesc *d) {
  unsigned s, spins = 0;
  while (!(d->control >> 31) && !dsp_load_acquire(ctx->dead)) {
    __asm__ volatile("%0=dmpoll" : "=r"(s) :: "memory");
    big_spin_pause(ctx, &spins);
  }
}
__attribute__((target("no-hvx")))
static inline void big_queue_chunk(BigState *st, uint8_t *slot) {
  if (st->stream.queued == st->stream.count) return;
  const int i = st->stream.queued++;
  st->stream.place[i % BIG_RING] = slot;
  big_transfer(st, &st->stream.d[i % BIG_RING], st->stream.base + st->stream.list[2 * i], slot, st->stream.list[2 * i + 1]);
}
__attribute__((target("no-hvx")))
static inline void big_stream_start(BigState *st) {
  st->stream.queued = st->stream.used = 0;
  st->stream.tail = 0;
  for (int i = 0; i < BIG_SLOTS; i++) big_queue_chunk(st, st->stream.vtcm + i * BIG_SLOT);
}
__attribute__((target("no-hvx")))
static inline void big_stream_grow(BigState *st, int more) {
  for (int i = 0; i < more; i++) big_queue_chunk(st, st->stream.vtcm - (i + 1) * BIG_SLOT);
}
__attribute__((target("no-hvx")))
static inline const uint8_t *big_chunk(DspCtx *ctx, BigState *st, int ahead) {
  const int i = st->stream.used + ahead;
  big_arrive(ctx, &st->stream.d[i % BIG_RING]);
  return st->stream.place[i % BIG_RING];
}
__attribute__((target("no-hvx")))
static inline void big_stream_stop(DspCtx *ctx, BigState *st) {
  for (int i = 0; st->stream.used + i < st->stream.queued; i++) big_chunk(ctx, st, i);
}
__attribute__((target("no-hvx")))
static inline void big_free_chunk(BigState *st) {
  uint8_t *slot = st->stream.place[st->stream.used++ % BIG_RING];
  big_queue_chunk(st, slot);
}

/* HMX v68 core ops (fixed-register instruction encodings) */
static inline __attribute__((always_inline)) void big_hmx_start(const void *bias) {
  register const void *r3 __asm__("r3") = bias;
  __asm__ volatile(".word 0x9203c3fe\n.word 0xa6e0c011\n" :: "r"(r3) : "memory");
}
static inline __attribute__((always_inline)) void big_hmx_add(const void *act, const void *weight, int tiles) {
  register const void *r0 __asm__("r0") = act;
  register const void *r1 __asm__("r1") = weight;
  register unsigned r4 __asm__("r4") = (unsigned)tiles * 2048u - 1u;
  register unsigned r5 __asm__("r5") = (unsigned)tiles * 1024u - 1u;
  __asm__ volatile(".word 0x920044e0, 0x9201e5e0\n" :: "r"(r0), "r"(r1), "r"(r4), "r"(r5) : "memory");
}
static inline __attribute__((always_inline)) void big_hmx_store(void *out) {
  register void *r2 __asm__("r2") = out;
  register unsigned r6 __asm__("r6") = 0;
  __asm__ volatile(".word 0xa6e2e60a\n" :: "r"(r2), "r"(r6) : "memory");
}

typedef struct {
  const uint8_t *in;
  int in_stride;
  uint8_t *out;
  int tile_stride, site_stride, ring;
  volatile int *busy;
  uint8_t *low;
  int low_ring;
  volatile int *low_busy;
} BigPlace;

__attribute__((target("no-hvx")))
static inline void big_until_free(DspCtx *ctx, volatile int *flag) {
  unsigned spins = 0;
  while (dsp_load_acquire(flag) && !dsp_load_acquire(ctx->dead)) big_spin_pause(ctx, &spins);
}

__attribute__((noinline, target("no-hvx")))
static void big_product(DspCtx *ctx, BigState *st, const BigPlace *p, int in_tiles, int out_tiles, int sites) {
  const int even = (in_tiles + 1) & ~1, segments = (in_tiles + 63) / 64, passes = p->low ? 2 : 1, per = segments > 1 ? 1 : 64 / even / passes;
  for (int n = 0; n < out_tiles; n += per) {
    const int count = out_tiles - n < per ? out_tiles - n : per;
    const uint8_t *w[4];
    for (int s = 0; s < (sites > 1 ? segments : 1); s++) w[s] = big_chunk(ctx, st, s);
    for (int k = 0; k < count; k++) {
      const int at = p->ring ? (n + k) % p->ring : n + k;
      uint8_t *y = p->out + at * p->tile_stride;
      if (p->busy) big_until_free(ctx, &p->busy[at]);
      if (segments == 1) {
        for (int pass = 0; pass < passes; pass++) {
          const int i = k * passes + pass;
          const uint8_t *weight = w[0] + i * even * 1024, *bias = w[0] + count * passes * even * 1024 + i * 256;
          int stride = p->site_stride;
          if (pass) {
            const int l = (n + k) % p->low_ring;
            if (p->low_busy) big_until_free(ctx, &p->low_busy[l]);
            y = p->low + l * sites * 2048;
            stride = 2048;
          }
          for (int t = 0; t < sites; t++) {
            big_hmx_start(bias);
            big_hmx_add(p->in + t * p->in_stride, weight, in_tiles);
            big_hmx_store(y + t * stride);
          }
        }
      } else {
        const uint8_t *bias = w[0] + 65536;
        for (int t = 0; t < sites; t++) {
          big_hmx_start(bias);
          for (int s = 0; s < segments; s++)
            big_hmx_add(p->in + t * p->in_stride + s * 131072, sites > 1 || !s ? w[s] : big_chunk(ctx, st, s),
                        s + 1 < segments ? 64 : in_tiles - 64 * s);
          big_hmx_store(y + t * p->site_stride);
        }
      }
      if (p->busy || p->low_busy) {
        __asm__ volatile("{ syncht }" ::: "memory");
        if (p->busy) dsp_store_release(&p->busy[at], 1);
        if (p->low_busy) dsp_store_release(&p->low_busy[(n + k) % p->low_ring], 1);
        dsp_add_release(ctx->tiles_done, 1);
      }
    }
    if (!p->busy && !p->low_busy) {
      __asm__ volatile("{ syncht }" ::: "memory");
      dsp_add_release(ctx->tiles_done, count);
    }
    for (int s = 0; s < segments; s++) big_free_chunk(st);
  }
}

__attribute__((target("no-hvx")))
static inline const void *big_take(const uint8_t **cur, int bytes) {
  const void *p = *cur;
  *cur += (bytes + 127) & ~127;
  return p;
}
"""

# ***** Quantized HVX vector primitives (GeLU, 7x7 depthwise, LayerNorm) *****

BIG_VECTOR_C = BIG_STATE_C + r"""
static inline VV big_lookup(V index, V table) {
  VV r = Q6_Wh_vlut16_VbVhR(index, table, 0);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 1);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 2);
  return Q6_Wh_vlut16or_WhVbVhR(r, index, table, 3);
}

static inline __attribute__((always_inline)) void big_gelu_loop(V *restrict x, int stride, int sites, const BigGeluTile *g, const V *lines, const V *restrict more) {
  const V sign = SIGN, c0 = lines[0], c1 = lines[1], limit = big_splat(g->limit), scale = g->scale, zero = g->zero, part = big_splat(511), none = Q6_V_vzero();
  const int shift = g->shift, size = g->size * 0x10001;
#define B_EACH(m) m(0) m(1) m(2) m(3)
#define B_IN(k) V a##k = x[i + k];
#define B_ADD_LOW(k) a##k = Q6_Vuh_vadd_VuhVuh_sat(a##k, more[k]);
#define B_SPLIT(k) a##k = XOR(a##k, sign); V u##k = Q6_Vh_vasl_VhR(Q6_Vh_vmin_VhVh(Q6_Vh_vabs_Vh_sat(a##k), limit), shift);
#define B_PLACE(k) const V n##k = Q6_Vuh_vlsr_VuhR(u##k, 9); u##k = Q6_Vh_vasl_VhR(Q6_V_vand_VV(u##k, part), 6);
#define B_OUT(k) a##k = Q6_Vh_vsub_VhVh(Q6_Vh_vmax_VhVh(a##k, none), Q6_Vh_vmpy_VhRh_s1_rnd_sat(h##k, size)); \
                 x[i + k] = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(a##k, scale), zero);
  for (int t = 0; t < sites; t++, x += stride) {
    for (int i = 0; i < 16; i += 4) {
      B_EACH(B_IN) if (more) { B_EACH(B_ADD_LOW) more += 4; }
      B_EACH(B_SPLIT) B_EACH(B_PLACE)
      const V index = Q6_Vb_vshuffe_VbVb(n1, n0), index2 = Q6_Vb_vshuffe_VbVb(n3, n2);
      const VV b01 = big_lookup(index, c0), s01 = big_lookup(index, c1), b23 = big_lookup(index2, c0), s23 = big_lookup(index2, c1);
      const V h0 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(b01), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(s01), u0)),
              h1 = Q6_Vh_vadd_VhVh(Q6_V_hi_W(b01), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(s01), u1)),
              h2 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(b23), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(s23), u2)),
              h3 = Q6_Vh_vadd_VhVh(Q6_V_hi_W(b23), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(s23), u3));
      B_EACH(B_OUT)
    }
  }
#undef B_EACH
#undef B_IN
#undef B_ADD_LOW
#undef B_SPLIT
#undef B_PLACE
#undef B_OUT
}
static __attribute__((noinline)) void big_gelu_tile(V *x, int stride, int sites, const BigGeluTile *g, const V *lines) { big_gelu_loop(x, stride, sites, g, lines, 0); }
static __attribute__((noinline)) void big_gelu_tile2(V *x, int stride, int sites, const BigGeluTile *g, const V *lines, const V *more) { big_gelu_loop(x, stride, sites, g, lines, more); }

#define B_TURN(value) do { \
  const V g = value; \
  V even = q[0], odd = q[1]; \
  even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, a, w0); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, b, o0); \
  even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, b, w1); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, d, o1); \
  even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, d, w2); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, e, o2); \
  even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, e, w3); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, g, o3); \
  q[0] = even; q[1] = odd; q += 2; a = b; b = d; d = e; e = g; \
} while (0)

static __attribute__((noinline)) void big_filter_pass(const V *x, int stride, V *restrict acc, const V *w, int height, int cols, int row0, int row1, int shift) {
  const V none = Q6_V_vzero(), w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const V o0 = Q6_Vh_vshuffe_VhVh(w1, Q6_Vuw_vlsr_VuwR(w0, 16)), o1 = Q6_Vh_vshuffe_VhVh(w2, Q6_Vuw_vlsr_VuwR(w1, 16)),
          o2 = Q6_Vh_vshuffe_VhVh(w3, Q6_Vuw_vlsr_VuwR(w2, 16)), o3 = Q6_Vuw_vlsr_VuwR(w3, 16);
  for (int y = row0; y < row1; y++) {
    const int k = y + shift, n = cols < 16 ? cols : 16;
    if (k < 0 || k >= height) continue;
    V *restrict q = acc + (y - row0) * 2 * cols;
    const V *restrict p = x + ((k * cols) >> 4) * stride + ((k * cols) & 15);
    V a = none, b = none, d = p[0], e = p[1];
    for (int left = cols; left; left -= n) {
      const V *restrict r = p + 2;
      for (int i = 0; i < n - 2; i++) B_TURN(*r++);
      p += stride;
      if (left > n) { B_TURN(p[0]); B_TURN(p[1]); }
      else { B_TURN(none); B_TURN(none); }
    }
  }
}

static __attribute__((noinline)) void big_depthwise_rows(V *acc, const V *x, int x_stride, V *z, int z_stride, const V *params, int height, int width, int row0, int row1) {
  const int cols = width / 2, block = 64 / cols;
  const V bias = params[28], shift = params[29];
  for (int y = row0; y < row1; y += block) {
    const int end = y + block < row1 ? y + block : row1, count = (end - y) * cols;
    for (int i = 0; i < 2 * count; i++) acc[i] = bias;
    for (int r = 0; r < 7; r++) big_filter_pass(x, x_stride, acc, params + 4 * r, height, cols, y, end, r - 3);
    for (int i = 0, s = (y - row0) * cols; i < count; i++, s++)
      z[(s >> 4) * z_stride + (s & 15)] = Q6_Vh_vsat_VwVw(Q6_Vw_vasr_VwVw(acc[2 * i + 1], shift), Q6_Vw_vasr_VwVw(acc[2 * i], shift));
  }
}

static __attribute__((noinline)) void big_norm_tile(const V *d, V *out, int tiles, const BigNormParams *p, const V *fi, int flip, int extra, int ex) {
  V sums[16], squares[16];
  int g[32] __attribute__((aligned(128))), o[32] __attribute__((aligned(128)));
  const V change = big_splat(flip), none = Q6_V_vzero();
  const VV zero = Q6_W_vcombine_VV(none, none);
  for (int i = 0; i < 16; i += 2) {
    VV s1 = zero, s2 = zero, t1 = zero, t2 = zero;
    const V *restrict a = d + i, *restrict f = fi;
    for (int c = 0; c < tiles; c++, a += 16, f += 2) {
      const V h = *f, r = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a[0], h), q = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a[1], h);
      s2 = Q6_Ww_vmpyacc_WwVhVh(s2, r, r); t2 = Q6_Ww_vmpyacc_WwVhVh(t2, q, q);
      s1 = Q6_Ww_vaddacc_WwVhVh(s1, r, none); t1 = Q6_Ww_vaddacc_WwVhVh(t1, q, none);
    }
    sums[i] = BIG_BOTH(s1); squares[i] = BIG_BOTH(s2);
    sums[i + 1] = BIG_BOTH(t1); squares[i + 1] = BIG_BOTH(t2);
  }
  const V inverse = F(p->inverse), mean = mulf(whole_to_float(big_pair_sums(sums)), inverse),
          var = addf(subf(mulf(whole_to_float(big_pair_sums(squares)), inverse), mulf(mean, mean)), F(p->eps)), y = roots_vec(var);
  const V G = big_nearest_codes(y, p->gain, 32767), O = big_nearest_codes(subf(F(p->center), mulf(mean, y)), p->offset, 32767);
  *(V *)g = Q6_Vh_vpacke_VwVw(G, G); *(V *)o = Q6_Vh_vpacke_VwVw(O, O);
  const int R = p->shift;
  for (int i = 0; i < 16; i += 2) {
    const V g0 = Q6_V_vsplat_R(g[i]), o0 = Q6_V_vsplat_R(o[i]), g1 = Q6_V_vsplat_R(g[i + 1]), o1 = Q6_V_vsplat_R(o[i + 1]);
    const V *restrict a = d + i, *restrict f = fi + 1;
    V *restrict yv = out + i;
    for (int c = 0; c < tiles; c++, a += 16, f += 2, yv += 16) {
      const V I = *f;
      const VV s = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(a[0], g0), o0, I), t = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(a[1], g1), o1, I);
      yv[0] = XOR(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(s), Q6_V_lo_W(s), R), change);
      yv[1] = XOR(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(t), Q6_V_lo_W(t), R), change);
    }
  }
  for (int i = 0; i < ex * 16; i++) out[extra + i] = XOR(big_low_part(XOR(out[i], change)), change);
}

static void big_params_task(const DspJob *j, int w, int i) { (void)w; (void)i; big_copy((V *)j->z, (const V *)j->p, j->n); }

static void big_gelu_task(const DspJob *j, int w, int i) {
  (void)w;
  const BigGeluTile *p = (const BigGeluTile *)j->p;
  if ((i + 3) * j->per <= j->hidden) big_fetch(p + (i + 2) * j->per, j->per * (int)sizeof(BigGeluTile));
  for (int n = i * j->per; n < (i + 1) * j->per; n++) big_gelu_tile((V *)j->h + n * 16, j->hidden * 16, j->sites, p + n, g_st->A.gelu_lines);
}
static void big_gelu2_task(const DspJob *j, int w, int i) {
  (void)w;
  const BigGeluTile *p = (const BigGeluTile *)j->p;
  for (int n = i * j->per; n < (i + 1) * j->per; n++) {
    big_gelu_tile2((V *)j->h + n * 16, j->hidden * 16, j->sites, p + n, g_st->A.gelu_lines, (const V *)j->q + (n % BIG_LOWS) * j->sites * 16);
    dsp_store_release(&g_st->low_busy[n % BIG_LOWS], 0);
  }
}
static void big_update2_task(const DspJob *j, int w, int c) {
  (void)w;
  const V sign = SIGN;
  const V *b = (const V *)j->b + (c % BIG_RING_B) * j->sites * 16, *l = (const V *)j->q + (c % BIG_LOWS) * j->sites * 16;
  V *x = (V *)j->x + c * 16;
  for (int t = 0; t < j->sites; t++, b += 16, l += 16, x += j->tiles * 16)
    for (int i = 0; i < 16; i++) x[i] = Q6_Vh_vadd_VhVh_sat(x[i], XOR(Q6_Vuh_vadd_VuhVuh_sat(b[i], l[i]), sign));
  dsp_store_release(&g_st->busy[c % BIG_RING_B], 0);
  dsp_store_release(&g_st->low_busy[c % BIG_LOWS], 0);
}
static inline void big_add_residual(const DspJob *j, int c) {
  const V sign = SIGN;
  const V *b = (const V *)j->b + (c % BIG_RING_B) * j->sites * 16;
  V *x = (V *)j->x + c * 16;
  for (int t = 0; t < j->sites; t++, b += 16, x += j->tiles * 16)
    for (int i = 0; i < 16; i++) x[i] = Q6_Vh_vadd_VhVh_sat(x[i], XOR(b[i], sign));
  dsp_store_release(&g_st->busy[c % BIG_RING_B], 0);
}
static void big_update_task(const DspJob *j, int w, int c) { (void)w; big_add_residual(j, c); }
static void big_filter_task(const DspJob *j, int w, int c) {
  const V *f = (const V *)j->q + c * BIG_FILTER;
  if (c + 2 < j->tiles) big_fetch(f + 2 * BIG_FILTER, BIG_FILTER * 128);
  const int rows = j->per ? j->per : j->height, first = j->band * rows;
  big_depthwise_rows(g_st->scratch[w], g_st->M.x + c * 16, j->tiles * 16, (V *)j->z + c * 16, j->n * 16, f, j->height, j->width, first, first + rows);
}
static void big_update_filter_task(const DspJob *j, int w, int c) { big_add_residual(j, c); big_filter_task(j, w, c); }
static void big_norm_task(const DspJob *j, int w, int t) {
  (void)w;
  const BigNormParams *p = (const BigNormParams *)j->p;
  V *z = (V *)j->z + t * j->n * 16;
  big_norm_tile(z, z, j->tiles, p, j->q ? (const V *)j->q : p->fi, 0x8000, j->tiles * 16, j->n - j->tiles);
}
static void big_values(const V *codes, const V *steps, float *out, int last) {
  for (int c = 0; c < BIG_CT; c++) {
    V s;
    if (last) s = Q6_Vw_vasr_VwR(codes[c * 16 + 15], 16);
    else {
      VV t = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
      for (int i = 0; i < 16; i++) t = Q6_Ww_vaddacc_WwVhVh(t, codes[c * 16 + i], Q6_V_vzero());
      s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(t), Q6_V_hi_W(t));
    }
    ((V *)out)[c] = mulf(mulf(to_float(s), steps[c]), F(last ? 1.0f : 1.0f / 32.0f));
  }
}
static void big_values_task(const DspJob *j, int w, int i) { (void)w; (void)i; big_values((const V *)j->x, (const V *)j->p, (float *)j->z, j->n); }
"""

# ***** Desire, traffic convention, and delay encoders *****

BIG_ENCODE_C = BIG_STATE_C + r"""
static void big_encode_one(const BigEncoder *e, const float *x, V y[16], const V *silu_curve) {
  V t[16];
  for (int i = 0; i < 16; i++) t[i] = e->a[i];
  for (int k = 0; k < e->inputs; k++)
    if (x[k] != 0.0f) {
      const V v = F(x[k]);
      for (int i = 0; i < 16; i++) t[i] = maddf(e->A[k * 16 + i], v, t[i]);
    }
  hvx_rectify_buf(t, t, 16, silu_curve);
  V s[16];
  for (int i = 0; i < 16; i++) s[i] = Q6_V_vzero();
  const float *f = (const float *)t;
  for (int k = 0; k < BIG_FEATURE; k++) {
    const V v = F(f[k]);
    if (!(k & 7) && k + 16 < BIG_FEATURE) big_fetch(e->B + (k + 8) * 16, 16384);
    for (int i = 0; i < 16; i++) s[i] = Q6_Vqf32_vadd_Vqf32Vqf32(s[i], Q6_Vqf32_vmpy_VsfVsf(e->B[k * 16 + i], v));
  }
  for (int i = 0; i < 16; i++) y[i] = SF(s[i]);
}

static void big_encode_tokens(BigState *st, float (*past)[8], float (*last)[BIG_WINDOW], V (*out)[BIG_FRAMES][BIG_CT], int changed) {
  for (int t = 0; t < BIG_FRAMES; t++) {
    float v[BIG_WINDOW];
    int same = !changed;
    for (int g = 0; g < 25; g++)
      for (int c = 0; c < 8; c++) {
        float m = past[(t + g) * 4][c];
        for (int k = 1; k < 4; k++) if (past[(t + g) * 4 + k][c] > m) m = past[(t + g) * 4 + k][c];
        v[g * 8 + c] = m;
        if (m != last[t][g * 8 + c]) same = 0;
      }
    if (same) continue;
    int at = -1;
    for (int k = 0; k < BIG_KEPT && at < 0; k++)
      if (st->kept[k].valid) {
        int equal = 1;
        for (int c = 0; c < BIG_WINDOW && equal; c++) equal = st->kept[k].x[c] == v[c];
        if (equal) at = k;
      }
    if (at < 0) {
      at = st->next_kept;
      st->next_kept = (st->next_kept + 1) % BIG_KEPT;
      for (int c = 0; c < BIG_WINDOW; c++) st->kept[at].x[c] = v[c];
      for (int s = 0; s < 2; s++) big_encode_one(&st->encoder[s][0], v, st->kept[at].y[s], st->silu_curve);
      st->kept[at].valid = 1;
    }
    for (int s = 0; s < 2; s++)
      for (int c = 0; c < BIG_CT; c++) {
        float y[32] __attribute__((aligned(128)));
        int16_t q[64] __attribute__((aligned(128)));
        *(V *)y = mulf(addf(st->kept[at].y[s][c], st->others[s][c]), st->inverse_step[s][c]);
        for (int k = 0; k < 32; k++) q[2 * k] = q[2 * k + 1] = (int16_t)big_nearest(y[k], 32767);
        out[s][t][c] = *(V *)q;
      }
    for (int c = 0; c < BIG_WINDOW; c++) last[t][c] = v[c];
  }
}

static void big_encode_task(const DspJob *j, int w, int i) {
  (void)w; (void)i;
  BigState *st = (BigState *)j->x;
  const float *x = (const float *)j->p;
  int changed = !st->encoded;
  for (int k = 0; k < 131; k++) for (int c = 0; c < 8; c++) st->desires[k][c] = st->desires[k + 1][c];
  for (int c = 0; c < 8; c++) st->desires[131][c] = x[c];
  if (!st->encoded || x[8] != st->seen[0] || x[9] != st->seen[1] || x[10] != st->seen[2] || x[11] != st->seen[3]) {
    for (int k = 0; k < 4; k++) st->seen[k] = x[8 + k];
    for (int s = 0; s < 2; s++) {
      V a[16], b[16];
      big_encode_one(&st->encoder[s][1], st->seen, a, st->silu_curve);
      big_encode_one(&st->encoder[s][2], st->seen + 2, b, st->silu_curve);
      for (int k = 0; k < 16; k++) st->others[s][k] = addf(a[k], b[k]);
    }
    changed = 1;
    st->guessed_once = 0;
  }
  big_encode_tokens(st, st->desires, st->windows, st->encodings, changed);
  st->encoded = 1;
  if (st->known_for >= 0) {
    V d = Q6_V_vzero();
    for (int s = 0; s < 2; s++)
      for (int t = 0; t < BIG_OLD; t++)
        for (int c = 0; c < BIG_CT; c++) d = Q6_V_vor_VV(d, XOR(st->encodings[s][t][c], st->guessed[s][t][c]));
    for (int k = 64; k >= 4; k >>= 1) d = Q6_V_vor_VV(d, Q6_V_vror_VR(d, k));
    if (Q6_R_vextract_VR(d, 0)) st->known_for = -1;
  }
}

static void big_guess_task(const DspJob *j, int w, int i) {
  (void)w; (void)i;
  BigState *st = (BigState *)j->x;
  for (int k = 0; k < 131; k++) for (int c = 0; c < 8; c++) st->later[k][c] = st->desires[k + 1][c];
  for (int c = 0; c < 8; c++) st->later[131][c] = 0.0f;
  big_encode_tokens(st, st->later, st->guess, st->guessed, !st->guessed_once);
  st->guessed_once = 1;
}

static void big_camera_task(const DspJob *j, int w, int i) {
  (void)w;
  big_fetch((const V *)j->x + i * 256, 32768);
  big_copy((V *)j->z + i * 256, (const V *)j->x + i * 256, 256);
}
static void big_params_copy_task(const DspJob *j, int w, int i) {
  (void)w; (void)i;
  big_copy((V *)j->z, (const V *)j->p, j->n);
}
"""

# ***** Vision Stem & Downsample Tasks *****

BIG_STEM_C = BIG_VECTOR_C + r"""
static void big_pixels_task(const DspJob *j, int w, int t) {
  (void)w;
  const int site = j->band * 4 + t, row = site / 2, half = site % 2;
  V *out = (V *)j->z + t * 24 * 16;
  const V none = Q6_V_vzero(), offset = big_splat(32640);
  const uint8_t *const *imgs = g_st->planes;
  for (int k = 0; k < 12; k++) {
    V v[8], a[8];
    for (int i = 0; i < 8; i++) v[i] = ((const V *)(imgs[2 * k + i / 4] + (row * 4 + i % 4) * 256))[half];
    for (int i = 0; i < 4; i++) { VV p = Q6_W_vshuff_VVR(v[i + 4], v[i], -4); a[i] = Q6_V_lo_W(p); a[i + 4] = Q6_V_hi_W(p); }
    for (int i = 0; i < 8; i += 4)
      for (int m = 0; m < 2; m++) { VV p = Q6_W_vshuff_VVR(a[i + m + 2], a[i + m], -8); v[i + m] = Q6_V_lo_W(p); v[i + m + 2] = Q6_V_hi_W(p); }
    for (int i = 0; i < 8; i += 2) {
      VV p = Q6_W_vshuff_VVR(v[i + 1], v[i], -16);
      for (int m = 0; m < 2; m++) {
        const V four = m ? Q6_V_hi_W(p) : Q6_V_lo_W(p);
        for (int q = 0; q < 2; q++) {
          const V s = Q6_V_vror_VR(four, 64 * q), both = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(s, 32), s, -1));
          const V high = Q6_V_lo_W(Q6_W_vshuff_VVR(both, none, -1)), at = Q6_V_lo_W(Q6_W_vshuff_VVR(none, both, -1));
          V *y = out + k * 16 + i * 2 + m * 2 + q;
          y[0] = high;
          y[12 * 16] = Q6_Vh_vadd_VhVh(at, offset);
        }
      }
    }
  }
}

static void big_stem_norm_task(const DspJob *j, int w, int t) {
  (void)w;
  V *x = g_st->M.x + t * 8 * 16;
  const V sign = SIGN;
  const V *scale = (const V *)j->q;
  for (int i = 0; i < 8 * 16; i++) x[i] = XOR(x[i], sign);
  big_norm_tile(x, x, 8, (const BigNormParams *)j->p, ((const BigNormParams *)j->p)->fi, 0, 0, 0);
  for (int c = 0; c < 8; c++) {
    const V a = scale[2 * c], b = scale[2 * c + 1];
    for (int i = 0; i < 16; i++) x[c * 16 + i] = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(x[c * 16 + i], a), b);
  }
}
"""

BIG_DOWNSAMPLE_C = BIG_VECTOR_C + r"""
static void big_norm_x_task(const DspJob *j, int w, int t) {
  (void)w;
  V *x = g_st->M.x + t * j->tiles * 16;
  big_norm_tile(x, x, j->tiles, (const BigNormParams *)j->p, ((const BigNormParams *)j->p)->fi, 0, 0, 0);
}
static void big_patches_task(const DspJob *j, int w, int t) {
  (void)w;
  const V sign = SIGN;
  const int nc = j->tiles, wo = j->width / 2, T = j->band * j->sites + t, low = j->hidden > 4 * nc;
  V *out = (V *)j->z + t * j->hidden * 16;
  for (int ky = 0; ky < 2; ky++)
    for (int c = 0; c < nc; c++) {
      V *y0 = out + (2 * ky * nc + c) * 16, *y1 = y0 + nc * 16;
      for (int i = 0; i < 16; i++) {
        const int g = T * 32 + 2 * i, s = ((2 * (g / wo) + ky) * j->width + 2 * (g % wo)) / 2;
        const V a = g_st->M.x[((s >> 4) * nc + c) * 16 + (s & 15)], b = g_st->M.x[(((s + 1) >> 4) * nc + c) * 16 + ((s + 1) & 15)];
        const V e = Q6_Vh_vshuffe_VhVh(b, a), o = Q6_Vh_vshuffo_VhVh(b, a);
        y0[i] = XOR(e, sign); y1[i] = XOR(o, sign);
        if (low) { y0[4 * nc * 16 + i] = XOR(big_low_part(e), sign); y1[4 * nc * 16 + i] = XOR(big_low_part(o), sign); }
      }
    }
}
static void big_flip_task(const DspJob *j, int w, int t) {
  (void)w;
  const V sign = SIGN;
  const V *a = (const V *)j->b + t * j->n * 16;
  V *x = (V *)j->x + t * j->n * 16;
  for (int i = 0; i < j->n * 16; i++) x[i] = XOR(a[i], sign);
}
"""

BIG_STAGE_HELPER_C = BIG_VECTOR_C + r"""
__attribute__((target("no-hvx")))
static const BigGeluTile *big_block_params(const uint8_t **cur, int nc, const BigNormParams **norm, const V **filters) {
  const BigGeluTile *p = (const BigGeluTile *)big_take(cur, 4 * nc * (int)sizeof(BigGeluTile));
  *norm = (const BigNormParams *)big_take(cur, 128 + 2 * nc * 128);
  *filters = (const V *)big_take(cur, nc * BIG_FILTER * 128);
  return p;
}
__attribute__((target("no-hvx")))
static void big_vision_plan(BigState *st, int nc, int x_sites, int z_sites, int h_sites) {
  st->M.x = st->M.base;
  st->M.z = st->M.x + x_sites * nc * 16;
  st->M.h = st->M.z + z_sites * nc * 16;
  st->M.b = st->M.h + h_sites * 4 * nc * 16;
  st->scratch[0] = st->M.b + BIG_RING_B * h_sites * 16;
  st->scratch[1] = st->scratch[0] + BIG_SCRATCH;
  st->M.fi = st->scratch[1] + BIG_SCRATCH;
}
"""

# ***** Temporal Transformer & KV Cache Tasks *****

BIG_TEMPORAL_C = BIG_VECTOR_C + r"""
__attribute__((target("no-hvx")))
static void big_policy_plan(BigState *st) {
  V *m = st->M.base;
  st->A.x = m;
  st->A.n = st->A.kw = m + 288 * BIG_KB;
  st->A.q = m + 576 * BIG_KB;
  st->A.k = st->A.vw = m + 864 * BIG_KB;
  st->A.v = m + 1184 * BIG_KB;
  st->A.low = m + 1472 * BIG_KB;
  st->A.p[0] = m + 1184 * BIG_KB;
  st->A.p[1] = st->A.p[0] + 180 * BIG_KB;
  st->A.qe[0] = st->A.p[1] + 180 * BIG_KB;
  st->A.qe[1] = st->A.qe[0] + 36 * BIG_KB;
  st->A.bias = (uint32_t *)(st->A.qe[1] + 36 * BIG_KB);
  st->A.plain = st->A.bias + BIG_HEADS * BIG_FRAMES * 64;
  st->A.exp_table = (V *)(st->A.plain + 64);
  st->A.h = m + 576 * BIG_KB;
  st->A.b = m + 1152 * BIG_KB;
  st->A.summary = m;
}
__attribute__((target("no-hvx")))
static void big_newest_plan(BigState *st) {
  V *m = st->M.base;
  const int old = BIG_OLD * 256;
  st->A.x = m - old;
  st->A.n = m + 32 * BIG_KB - old;
  st->A.q = m + 64 * BIG_KB - old;
  st->A.k = m + 96 * BIG_KB - old;
  st->A.v = m + 128 * BIG_KB - old;
  for (int i = 0; i < 2; i++) {
    st->A.p[i] = m + (160 + 36 * i) * BIG_KB - 2 * BIG_TRI(BIG_OLD) * 16;
    st->A.qe[i] = m + (232 + 4 * i) * BIG_KB - BIG_OLD * 32;
    st->sets[i].kw = m + (240 + 628 * i) * BIG_KB;
    st->sets[i].bias = st->sets[i].kw + BIG_KEYS;
    st->sets[i].vw = st->sets[i].bias + BIG_WORDS;
  }
  st->A.low = m + 160 * BIG_KB;
  st->A.plain = (uint32_t *)(m + 1496 * BIG_KB);
  st->A.exp_table = (V *)(st->A.plain + 64);
  st->A.summary = m + 1500 * BIG_KB;
  st->A.h = st->A.k + old;
  st->A.b = m + 1500 * BIG_KB;
}
__attribute__((target("no-hvx")))
static void big_use_set(BigState *st, int i) {
  st->A.kw = st->sets[i].kw;
  st->A.vw = st->sets[i].vw;
  st->A.bias = (uint32_t *)st->sets[i].bias;
}
__attribute__((target("no-hvx")))
static void big_load_set(BigState *st, int layer) {
  if (layer < 8) big_transfer(st, &st->sets[layer % 2].d, st->known + layer * BIG_KEEP, st->sets[layer % 2].kw, BIG_KEEP * 128);
}

static void big_constants_task(const DspJob *j, int w, int i) {
  (void)w; (void)i;
  const V sign = SIGN;
  V *f = (V *)j->z;
  const V *a = (const V *)j->x;
  for (int k = 0; k < 4; k++) g_st->A.exp_table[k] = g_st->exp_lines[k];
  ((V *)g_st->A.plain)[0] = Q6_V_vsplat_R(16 << 10);
  ((V *)g_st->A.plain)[1] = Q6_V_vsplat_R(32768);
  if (f) for (int k = 0; k < 256; k++) f[k] = XOR(a[k], sign);
}

static void big_join_task(const DspJob *j, int w, int c) {
  (void)w;
  const V *l = (const V *)j->q + (c % BIG_LOWS) * j->sites * 16;
  V *x = (V *)j->x + c * 16;
  for (int t = 0; t < j->sites; t++, l += 16, x += BIG_CT * 16)
    for (int i = 0; i < 16; i++) x[i] = Q6_Vuh_vadd_VuhVuh_sat(x[i], l[i]);
  dsp_store_release(&g_st->low_busy[c % BIG_LOWS], 0);
}

static inline __attribute__((always_inline)) void big_head_gains(const V *a, const BigHeadNorm *p, int gains[32]) {
  const V sign = SIGN, f0 = p->f[0], f1 = p->f[1];
  V sums[16];
  for (int i = 0; i < 16; i++) {
    const V r = Q6_Vh_vmpy_VhVh_s1_rnd_sat(XOR(a[i], sign), f0), s = Q6_Vh_vmpy_VhVh_s1_rnd_sat(XOR(a[16 + i], sign), f1);
    const VV t = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(r, r), s, s);
    sums[i] = BIG_BOTH(t);
  }
  const V G = big_nearest_codes(roots_vec(addf(mulf(whole_to_float(big_pair_sums(sums)), F(1.0f / 64.0f)), F(p->eps))), p->gain, 32767);
  *(V *)gains = Q6_Vh_vpacke_VwVw(G, G);
}
static inline V big_scaled(V a, int g, int R, V b) {
  const VV t = Q6_Ww_vmpy_VhVh(XOR(a, SIGN), Q6_V_vsplat_R(g));
  return Q6_Vh_vadd_VhVh_sat(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(t), Q6_V_lo_W(t), R), b);
}

static void big_query_task(const DspJob *j, int w, int i) {
  (void)w;
  const BigHeadNorm *p = (const BigHeadNorm *)j->p;
  const int t = j->band + i / BIG_HEADS;
  V *a = g_st->A.q + (t * BIG_CT + (i % BIG_HEADS) * 2) * 16;
  int g[32] __attribute__((aligned(128)));
  big_head_gains(a, p, g);
  for (int n = 0; n < 2; n++)
    for (int k = 0; k < 16; k++) a[n * 16 + k] = XOR(big_scaled(a[n * 16 + k], g[k], p->shift, p->b[n]), SIGN);
}

static void big_key_task(const DspJob *j, int w, int i) {
  (void)w;
  const BigScoreParams *s = (const BigScoreParams *)j->p;
  const BigHeadNorm *p = &s->k;
  const int h = i % BIG_HEADS, t = j->band + i / BIG_HEADS;
  const V *a = g_st->A.k + (t * BIG_CT + h * 2) * 16;
  V *out = g_st->A.kw + (h * BIG_FRAMES + t) * 32;
  int g[32] __attribute__((aligned(128)));
  const V top = big_splat(32639), half = big_splat(128), ones = Q6_Vb_vsplat_R(1);
  V sum = Q6_V_vzero();
  big_head_gains(a, p, g);
  for (int n = 0; n < 2; n++) {
    V x[16], y[16];
    for (int k = 0; k < 16; k++) x[k] = Q6_Vh_vmin_VhVh(big_scaled(a[n * 16 + k], g[k], p->shift, p->b[n]), top);
    for (int k = 0; k < 8; k++) { VV v = Q6_W_vshuff_VVR(x[k + 8], x[k], -4); y[2 * k] = Q6_V_lo_W(v); y[2 * k + 1] = Q6_V_hi_W(v); }
    for (int k = 0; k < 8; k++) { VV v = Q6_W_vshuff_VVR(y[k + 8], y[k], -4); x[2 * k] = Q6_V_lo_W(v); x[2 * k + 1] = Q6_V_hi_W(v); }
    for (int k = 0; k < 8; k++) { VV v = Q6_W_vshuff_VVR(x[k + 8], x[k], -4); y[2 * k] = Q6_V_lo_W(v); y[2 * k + 1] = Q6_V_hi_W(v); }
    for (int k = 0; k < 8; k++) { VV v = Q6_W_vshuff_VVR(y[k + 8], y[k], -4); x[2 * k] = Q6_V_lo_W(v); x[2 * k + 1] = Q6_V_hi_W(v); }
    for (int d = 0; d < 8; d++) {
      const V u = x[2 * d], v = x[2 * d + 1];
      const V hi = Q6_Vb_vpacko_VhVh(Q6_Vh_vadd_VhVh(v, half), Q6_Vh_vadd_VhVh(u, half)), lo = Q6_Vb_vpacke_VhVh(v, u);
      V r = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(hi, 64), hi, -1));
      r = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(r, 64), r, -1));
      V q = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(lo, 64), lo, -1));
      q = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(q, 64), q, -1));
      out[n * 8 + d] = r; out[16 + n * 8 + d] = q;
      sum = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(sum, r, ones), q, ones);
    }
  }
  V *bias = (V *)(g_st->A.bias + (h * BIG_FRAMES + t) * 64);
  bias[0] = Q6_V_vsplat_R((s->e << 10) | s->m);
  bias[1] = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(s->b), Q6_Vw_vasl_VwR(sum, 7));
}

static void big_value_task(const DspJob *j, int w, int i) {
  (void)w;
  const int h = i % BIG_HEADS, t = j->band + i / BIG_HEADS;
  const V sign = SIGN, top = big_splat(32639), half = big_splat(128);
  for (int n = 0; n < 2; n++) {
    const V *a = g_st->A.v + (t * BIG_CT + h * 2 + n) * 16;
    V *out = g_st->A.vw + (h * 2 + n) * 160 + t * 8;
    for (int g = 0; g < 8; g++) {
      const V u = Q6_Vh_vmin_VhVh(XOR(a[2 * g], sign), top), v = Q6_Vh_vmin_VhVh(XOR(a[2 * g + 1], sign), top);
      const V hi = Q6_Vb_vshuffo_VbVb(Q6_Vh_vadd_VhVh(v, half), Q6_Vh_vadd_VhVh(u, half)), lo = Q6_Vb_vshuffe_VbVb(v, u);
#define B_ORDER(z) Q6_V_vor_VV(Q6_V_vand_VV(z, Q6_V_vsplat_R(0xff0000ff)), \
  Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vw_vasl_VwR(z, 8), Q6_V_vsplat_R(0x00ff0000)), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(z, 8), Q6_V_vsplat_R(0x0000ff00))))
      out[g] = B_ORDER(hi);
      out[80 + g] = B_ORDER(lo);
#undef B_ORDER
    }
  }
}

static void big_extra_task(const DspJob *j, int w, int i) {
  (void)w;
  const V sign = SIGN;
  const int t = j->band + i;
  const V *a = g_st->A.q + (t * BIG_CT + j->n * 2) * 16;
  V *out = (V *)j->z + t * 32;
  for (int k = 0; k < 32; k++) out[k] = XOR(big_low_part(XOR(a[k], sign)), sign);
}

static __attribute__((noinline)) void big_softmax_frame(V *p, int t, int shift) {
  const int tiles = t + 1;
  const V *exp_t = g_st->A.exp_table, *diag = g_st->diagonal;
  const V none = Q6_V_vzero(), c0 = exp_t[0], c1 = exp_t[1], c2 = exp_t[2], c3 = exp_t[3], fine = big_splat((1 << shift) - 1), most = big_splat(15), half = big_splat(128);
  V top[16], sums[16], *last = p + t * 16;
  VV total[16];
  int G[32] __attribute__((aligned(128))), e[32] __attribute__((aligned(128)));
  for (int i = 0; i < 16; i++) {
    top[i] = last[i] = Q6_V_vand_VV(last[i], diag[i]);
    total[i] = Q6_W_vcombine_VV(none, none);
  }
  for (int n = 0; n < t; n++) for (int i = 0; i < 16; i++) top[i] = Q6_Vuh_vmax_VuhVuh(top[i], p[n * 16 + i]);
  for (int i = 0; i < 16; i += 2) {
    V m = top[i], q = top[i + 1];
    for (int k = 64; k >= 4; k >>= 1) { m = Q6_Vuh_vmax_VuhVuh(m, Q6_V_vror_VR(m, k)); q = Q6_Vuh_vmax_VuhVuh(q, Q6_V_vror_VR(q, k)); }
    top[i] = m; top[i + 1] = q;
  }
#define B_POW(m, x, k, f) const V d##k = Q6_Vh_vsub_VhVh(m, x), k = Q6_Vuh_vmin_VuhVuh(Q6_Vuh_vlsr_VuhR(d##k, shift), most), f = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d##k, fine), 15 - shift)
#define B_STEP(e, f, c) e = Q6_Vh_vadd_VhVh(c, Q6_Vh_vmpy_VhVh_s1_rnd_sat(e, f))
  for (int n = 0; n < tiles; n++) {
    V *restrict a = p + n * 16;
    const V *restrict mask = diag;
    const int end = n == t;
    for (int i = 0; i < 16; i += 4) {
      B_POW(top[i], a[i], k0, f0); B_POW(top[i + 1], a[i + 1], k1, f1);
      B_POW(top[i + 2], a[i + 2], k2, f2); B_POW(top[i + 3], a[i + 3], k3, f3);
      V e0 = c3, e1 = c3, e2 = c3, e3 = c3;
      B_STEP(e0, f0, c2); B_STEP(e1, f1, c2); B_STEP(e2, f2, c2); B_STEP(e3, f3, c2);
      B_STEP(e0, f0, c1); B_STEP(e1, f1, c1); B_STEP(e2, f2, c1); B_STEP(e3, f3, c1);
      B_STEP(e0, f0, c0); B_STEP(e1, f1, c0); B_STEP(e2, f2, c0); B_STEP(e3, f3, c0);
      e0 = Q6_Vh_vlsr_VhVh(e0, k0); e1 = Q6_Vh_vlsr_VhVh(e1, k1); e2 = Q6_Vh_vlsr_VhVh(e2, k2); e3 = Q6_Vh_vlsr_VhVh(e3, k3);
      if (end) { e0 = Q6_V_vand_VV(e0, mask[i]); e1 = Q6_V_vand_VV(e1, mask[i + 1]); e2 = Q6_V_vand_VV(e2, mask[i + 2]); e3 = Q6_V_vand_VV(e3, mask[i + 3]); }
      a[i] = e0; a[i + 1] = e1; a[i + 2] = e2; a[i + 3] = e3;
      total[i] = Q6_Ww_vaddacc_WwVuhVuh(total[i], e0, none); total[i + 1] = Q6_Ww_vaddacc_WwVuhVuh(total[i + 1], e1, none);
      total[i + 2] = Q6_Ww_vaddacc_WwVuhVuh(total[i + 2], e2, none); total[i + 3] = Q6_Ww_vaddacc_WwVuhVuh(total[i + 3], e3, none);
    }
  }
#undef B_POW
#undef B_STEP
  for (int i = 0; i < 16; i++) sums[i] = BIG_BOTH(total[i]);
  const V all = whole_to_float(big_pair_sums(sums)), y = roots_vec(all),
          power = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(all, 23), Q6_V_vsplat_R(127));
  const V k = big_nearest_codes(mulf(mulf(y, y), Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(power, Q6_V_vsplat_R(15 + 127)), 23)), 1.0f, 65535);
  *(V *)G = Q6_Vh_vpacke_VwVw(k, k); *(V *)e = power;
  for (int i = 0; i < 16; i++) {
    const int s0 = e[2 * i] - 1, s1 = e[2 * i + 1] - 1;
    const V g = Q6_V_vsplat_R(G[i]), r0 = Q6_V_vsplat_R(1 << (s0 - 1)), r1 = Q6_V_vsplat_R(1 << (s1 - 1));
    V *restrict a = p + i, *restrict low = p + tiles * 16 + i;
    for (int n = 0; n < tiles; n++, a += 16, low += 16) {
      const VV v = Q6_Wuw_vmpy_VuhVuh(*a, g);
      const V yv = Q6_Vuh_vsat_VuwVuw(Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(v), r1), s1), Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(v), r0), s0));
      *a = yv;
      *low = Q6_Vuh_vlsr_VuhR(Q6_Vuh_vadd_VuhVuh_sat(yv, half), 8);
    }
  }
}

static void big_softmax_task(const DspJob *j, int w, int i) {
  (void)w;
  const int t = j->band - i;
  big_softmax_frame((V *)j->z + 2 * BIG_TRI(t) * 16, t, j->n);
}

static void big_tokens_task(const DspJob *j, int w, int i) {
  (void)w;
  const int t = j->band + i;
  big_norm_tile((const V *)j->x + t * BIG_CT * 16, (V *)j->z + t * BIG_CT * 16, BIG_CT, (const BigNormParams *)j->p, ((const BigNormParams *)j->p)->fi, 0x8000, 0, 0);
}

static void big_keep_part(V *d, const V *a, int n) {
  big_copy(d, a, n);
  __asm__ volatile("{ syncht }" ::: "memory");
  for (int i = 0; i < n * 4; i++) __asm__ volatile("dccleaninva(%0)" :: "r"((char *)d + i * 32) : "memory");
}
static void big_keep_task(const DspJob *j, int w, int i) {
  (void)w;
  V *d = (V *)j->h;
  big_keep_part(d + i * BIG_FRAMES * 32, g_st->A.kw + i * BIG_FRAMES * 32, BIG_OLD * 32);
  d += BIG_KEYS;
  big_keep_part(d + i * BIG_FRAMES * 2, (V *)g_st->A.bias + i * BIG_FRAMES * 2, BIG_OLD * 2);
  d += BIG_WORDS;
  for (int o = 0; o < 4; o++) big_keep_part(d + i * 320 + o * 80, g_st->A.vw + i * 320 + o * 80, BIG_OLD * 8);
}

static void big_store_task(const DspJob *j, int w, int i) { (void)w; (void)i; big_copy((V *)j->z, (const V *)j->x, j->n); }

static void big_tokens_in_task(const DspJob *j, int w, int i) {
  (void)w;
  const int t = j->band + i;
  const V(*const code)[BIG_FRAMES][BIG_CT] = (const V(*)[BIG_FRAMES][BIG_CT])j->b;
  const V *h = g_st->history[j->n] + ((j->per + BIG_HISTORY - 4 * (BIG_FRAMES - 1 - t)) % BIG_HISTORY) * 256;
  const V *scale = (const V *)j->p, *pos = (const V *)j->q + t * 256;
  V *x = g_st->A.x + t * 256;
  for (int c = 0; c < BIG_CT; c++) {
    const V a = scale[c], e = code[j->n][t][c];
    if (!(c & 3)) { big_fetch(h + (c + 4) * 16, 8192); big_fetch(pos + (c + 4) * 16, 8192); }
    for (int k = 0; k < 16; k++) x[c * 16 + k] = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(h[c * 16 + k], a), pos[c * 16 + k]), e);
  }
}

__attribute__((target("no-hvx")))
static int big_token_product(DspCtx *ctx, BigState *st, const V *in, V *out, int frames) {
  DspJob j = {0}; j.x = out; j.q = st->A.low; j.sites = frames;
  const int joined = ctx->post(big_join_task, &j, BIG_CT, 1, dsp_load_acquire(ctx->tiles_done) + 1, 1, -1);
  const BigPlace p = {
    (const uint8_t *)in, BIG_CT * 2048, (uint8_t *)out, 2048, BIG_CT * 2048, 0, 0,
    (uint8_t *)st->A.low, BIG_LOWS, st->low_busy
  };
  big_product(ctx, st, &p, BIG_CT, BIG_CT, frames);
  return joined;
}

__attribute__((noinline, target("no-hvx")))
static void big_attention(DspCtx *ctx, BigState *st, const uint8_t **cur, int q0, int q1, int k0, int k1, V *keep, DspDmaDesc *loaded) {
  const int frames = q1 - q0;
  const BigNormParams *np = (const BigNormParams *)big_take(cur, 128 + 2 * BIG_CT * 128);
  const BigScoreParams *s = (const BigScoreParams *)big_take(cur, (int)sizeof(BigScoreParams));
  DspJob j = {0}; j.x = st->A.x; j.z = st->A.n; j.p = np; j.band = k0;
  ctx->finish(ctx->post(big_tokens_task, &j, k1 - k0, 0, 0, 0, -1));
  int queries = -1, joined = -1;
  if (frames) {
    joined = big_token_product(ctx, st, st->A.n + q0 * BIG_CT * 16, st->A.q + q0 * BIG_CT * 16, frames);
    DspJob q = {0}; q.p = &s->q; q.band = q0;
    queries = ctx->post(big_query_task, &q, BIG_HEADS * frames, 0, 0, 0, joined);
  }
  big_token_product(ctx, st, st->A.n + k0 * BIG_CT * 16, st->A.k + k0 * BIG_CT * 16, k1 - k0);
  joined = big_token_product(ctx, st, st->A.n + k0 * BIG_CT * 16, st->A.v + k0 * BIG_CT * 16, k1 - k0);
  ctx->finish(joined);
  if (loaded) big_arrive(ctx, loaded);
  DspJob k = {0}; k.p = s; k.band = k0;
  int ready_kv = ctx->post(big_key_task, &k, BIG_HEADS * (k1 - k0), 0, 0, 0, -1);
  ready_kv = ctx->post(big_value_task, &k, BIG_HEADS * (k1 - k0), 0, 0, 0, ready_kv);
  if (keep) {
    DspJob c = {0}; c.h = keep;
    ready_kv = ctx->post(big_keep_task, &c, BIG_HEADS, 0, 0, 0, ready_kv);
  }
  ctx->finish(ready_kv);
  if (!frames) return;
  int soft[BIG_HEADS], ready[BIG_HEADS];
  for (int h = 0; h < 2; h++) {
    DspJob e = {0}; e.z = st->A.qe[h]; e.n = h; e.band = q0;
    ready[h] = ctx->post(big_extra_task, &e, frames, 1, dsp_load_acquire(ctx->tiles_done), 0, queries);
  }
  for (int h = 0; h <= BIG_HEADS; h++) {
    if (h < BIG_HEADS) {
      ctx->finish(ready[h]);
      for (int t = q0; t < q1; t++)
        for (int n = 0; n <= t; n++) {
          const uint8_t *kw = (const uint8_t *)(st->A.kw + (h * BIG_FRAMES + n) * 32);
          big_hmx_start(st->A.bias + (h * BIG_FRAMES + n) * 64);
          big_hmx_add(st->A.q + (t * BIG_CT + h * 2) * 16, kw, 2);
          big_hmx_add(st->A.qe[h % 2] + t * 32, kw + 2048, 2);
          big_hmx_store(st->A.p[h % 2] + (2 * BIG_TRI(t) + n) * 16);
        }
      __asm__ volatile("{ syncht }" ::: "memory");
      DspJob f = {0}; f.z = st->A.p[h % 2]; f.n = s->shift; f.band = q1 - 1;
      soft[h] = ctx->post(big_softmax_task, &f, frames, 0, 0, 0, -1);
    }
    if (h) {
      const int g = h - 1;
      ctx->finish(soft[g]);
      for (int t = q0; t < q1; t++)
        for (int o = 0; o < 2; o++) {
          const uint8_t *vw = (const uint8_t *)(st->A.vw + (g * 2 + o) * 160);
          const V *pt = st->A.p[g % 2] + 2 * BIG_TRI(t) * 16;
          big_hmx_start(st->A.plain);
          big_hmx_add(pt, vw, t + 1);
          big_hmx_add(pt + (t + 1) * 16, vw + 10240, t + 1);
          big_hmx_store(st->A.q + (t * BIG_CT + g * 2 + o) * 16);
        }
      __asm__ volatile("{ syncht }" ::: "memory");
      if (h + 1 < BIG_HEADS) {
        DspJob e = {0}; e.z = st->A.qe[g % 2]; e.n = h + 1; e.band = q0;
        ready[h + 1] = ctx->post(big_extra_task, &e, frames, 1, dsp_load_acquire(ctx->tiles_done), 0, -1);
      }
    }
  }
  V *ring = st->A.p[0] + 2 * BIG_TRI(q0) * 16;
  V *low = st->A.p[1] + 2 * BIG_TRI(q0) * 16;
  DspJob u = {0}; u.x = st->A.x + q0 * BIG_CT * 16; u.b = ring; u.q = low; u.sites = frames; u.tiles = BIG_CT;
  const int sum = ctx->post(big_update2_task, &u, BIG_CT, 1, dsp_load_acquire(ctx->tiles_done) + 1, 1, -1);
  const BigPlace o = {
    (uint8_t *)(st->A.q + q0 * BIG_CT * 16), BIG_CT * 2048, (uint8_t *)ring, frames * 2048, 2048,
    BIG_RING_B, st->busy, (uint8_t *)low, BIG_LOWS, st->low_busy
  };
  big_product(ctx, st, &o, BIG_CT, BIG_CT, frames);
  ctx->finish(sum);
}

__attribute__((noinline, target("no-hvx")))
static void big_token_mlp(DspCtx *ctx, BigState *st, const uint8_t **cur, V *x, V *n, V *h, V *b, int frames) {
  const BigNormParams *np = (const BigNormParams *)big_take(cur, 128 + 2 * BIG_CT * 128);
  const BigGeluTile *p = (const BigGeluTile *)big_take(cur, 2 * BIG_CT * (int)sizeof(BigGeluTile));
  V *keep = st->A.gelu_lines;
  st->A.gelu_lines = keep - 2;
  DspJob j = {0}; j.x = x; j.z = n; j.p = np;
  ctx->finish(ctx->post(big_tokens_task, &j, frames, 0, 0, 0, -1));
  V *low = b + BIG_RING_B * frames * 16;
  DspJob g = {0}; g.h = h; g.p = p; g.q = low; g.hidden = 2 * BIG_CT; g.sites = frames; g.per = 2;
  const int smooth = ctx->post(big_gelu2_task, &g, BIG_CT, 1, dsp_load_acquire(ctx->tiles_done) + 2, 2, -1);
  const BigPlace one = {
    (uint8_t *)n, BIG_CT * 2048, (uint8_t *)h, 2048, 2 * BIG_CT * 2048, 0, 0,
    (uint8_t *)low, BIG_LOWS, st->low_busy
  };
  big_product(ctx, st, &one, BIG_CT, 2 * BIG_CT, frames);
  DspJob u = {0}; u.x = x; u.b = b; u.q = low; u.sites = frames; u.tiles = BIG_CT;
  const int sum = ctx->post(big_update2_task, &u, BIG_CT, 1, dsp_load_acquire(ctx->tiles_done) + 1, 1, -1);
  ctx->finish(smooth);
  const BigPlace two = {
    (uint8_t *)h, 2 * BIG_CT * 2048, (uint8_t *)b, frames * 2048, 2048,
    BIG_RING_B, st->busy, (uint8_t *)low, BIG_LOWS, st->low_busy
  };
  big_product(ctx, st, &two, 2 * BIG_CT, BIG_CT, frames);
  ctx->finish(sum);
  st->A.gelu_lines = keep;
}
"""

# ***** Single-precision Policy Head HMX + HVX ops (runs in FLAG_NEED_HVX) *****

BIG_HEAD_F32_C = BIG_STATE_C + r"""
static inline float big_real(int x) { union { int i; float f; } u = {.i = x}; return u.f; }
static inline float big_total_qf(V q) {
  for (int r = 64; r >= 4; r >>= 1) q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, r));
  return big_real(Q6_R_vextract_VR(SF(q), 0));
}
static inline float big_peak_f32(const V *x, int n) {
  V m = Q6_V_vzero();
  const V mask = Q6_V_vsplat_R(0x7fffffff);
  for (int i = 0; i < n; i++) m = Q6_Vw_vmax_VwVw(m, Q6_V_vand_VV(x[i], mask));
  for (int r = 64; r >= 4; r >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, r));
  return big_real(Q6_R_vextract_VR(m, 0));
}
static __attribute__((noinline)) void big_f32_normalize(DspCtx *ctx, const V *x, V *y, int n, const V *p) {
  V s = Q6_V_vzero();
  for (int i = 0; i < n; i++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, x[i]);
  const V mean = F(big_total_qf(s) / (float)(n * 32));
  s = Q6_V_vzero();
  for (int i = 0; i < n; i++) {
    V d = subf(x[i], mean);
    s = Q6_Vqf32_vadd_Vqf32Vqf32(s, Q6_Vqf32_vmpy_VsfVsf(d, d));
  }
  const V scale = F(1.0f / ctx->sqrtf_fn(big_total_qf(s) / (float)(n * 32) + 1e-5f));
  for (int i = 0; i < n; i++) y[i] = maddf(mulf(subf(x[i], mean), scale), p[i], p[n + i]);
}
static inline __attribute__((always_inline)) void big_hmx_sums16(const void *act, const uint8_t *weight, uint8_t *out, const uint8_t *bias, unsigned limit, int plane) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight;
  register void *r2 __asm__("r2") = out; register const void *r3 __asm__("r3") = bias;
  register unsigned r4 __asm__("r4") = limit; register unsigned r8 __asm__("r8") = limit / 2;
  register const void *r5 __asm__("r5") = bias + 256; register void *r7 __asm__("r7") = out + 2048;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n"
                   ".word 0xa6e2e60e\n.word 0x9205c3fe\n.word 0xa6e7e60b\n"
                   :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7), "r"(r8) : "r6", "memory");
  register const void *l1 __asm__("r1") = weight + plane;
  register void *l2 __asm__("r2") = out + 4096;
  register const void *l3 __asm__("r3") = bias + 512;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n.word 0xa6e2e60a\n"
                   :: "r"(r0), "r"(l1), "r"(l2), "r"(l3), "r"(r4), "r"(r8) : "r6", "memory");
}
static inline __attribute__((always_inline)) void big_hmx_sums8(const void *act, const uint8_t *weight, uint8_t *out, const uint8_t *bias, unsigned limit) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight;
  register void *r2 __asm__("r2") = out; register const void *r3 __asm__("r3") = bias;
  register unsigned r4 __asm__("r4") = limit; register unsigned r8 __asm__("r8") = limit / 2;
  register const void *r5 __asm__("r5") = bias + 256; register void *r7 __asm__("r7") = out + 2048;
  __asm__ volatile(".word 0x9203c3fe\n.word 0x78004006, 0xa6e0c011\n.word 0x920044e0, 0x9201e8e0\n"
                   ".word 0xa6e2e60e\n.word 0x9205c3fe\n.word 0xa6e7e60b\n"
                   :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r7), "r"(r8) : "r6", "memory");
}
static __attribute__((noinline)) void big_f32_matrix(DspCtx *ctx, BigState *st, const float *in, float *out, int inputs, int outputs, int planes) {
  V *const engine = (V *)ctx->vtcm;
  const int kt = inputs / 32, nt = outputs / 32, per_chunk = BIG_SLOT / (kt * 1024 * planes + 1024);
  const V sign = SIGN, magic = F(MAGIC);
  float pa = big_peak_f32((const V *)in, kt);
  float step = (pa > 1e-12f ? pa : 1e-12f) / 32767.0f;
  const V ia = F(1.0f / step);
  for (int k = 0; k < kt; k++) {
    V x = maddf(((const V *)in)[k], ia, magic);
    engine[k * 16] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(magic, x), sign);
  }
  uint8_t *const tiles = (uint8_t *)(engine + 640);
  const V high = Q6_V_vsplat_R(0xffff), half = Q6_V_vsplat_R(32768);
  for (int first = 0; first < nt; first += per_chunk) {
    const int count = nt - first < per_chunk ? nt - first : per_chunk;
    const uint8_t *w = big_chunk(ctx, st, 0), *words = w + count * kt * 1024 * planes;
    for (int n = 0; n <= count; n++) {
      if (n < count) {
        uint8_t *set = tiles + (n & 1) * 6144;
        if (planes == 2) big_hmx_sums16(engine, w + n * kt * 2048, set, words + n * 1024, (unsigned)kt * 2048u - 1u, kt * 1024);
        else big_hmx_sums8(engine, w + n * kt * 1024, set, words + n * 1024, (unsigned)kt * 2048u - 1u);
      }
      if (!n) continue;
      const uint8_t *t = words + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;
      const V scale = ((const V *)t)[6], bias = ((const V *)t)[7];
      const V C = ((volatile V *)set)[0], N = ((volatile V *)set)[16], L = ((volatile V *)set)[32];
      V c = Q6_V_vand_VV(C, high), f = Q6_V_vand_VV(N, high), l = Q6_V_vand_VV(L, high);
      V k = Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(c, 9), Q6_V_vsplat_R(1 << 24)), f);
      V th = Q6_Vw_vadd_VwVw(f, Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(k, half), 16), 16));
      V tl = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(l, 5), Q6_V_vsplat_R((1 << 20) - 16 - 128));
      V sum = planes == 2 ? maddf(to_float(th), F(256.0f), to_float(tl)) : maddf(to_float(th), F(256.0f), F(128.0f));
      ((V *)out)[first + n - 1] = maddf(mulf(sum, scale), F(step), bias);
    }
    big_free_chunk(st);
  }
}
"""

# ***** Tinygrad Custom Kernel Wrappers *****

def big_reset(state:Tensor, params:Tensor, floats_off:int) -> Tensor:
  """Initialize BigDriving persistent state: pointers, diagonal attention mask, history empty summaries, zeroed 5-frame ring."""
  fxn = dsp_kernel(
    f"big_reset_{floats_off}",
    toplevel=BIG_STATE_C,
    body=f"""
    uint8_t *base = (uint8_t *)$0;
    BigState *st = (BigState *)base;
    const uint8_t *p = (const uint8_t *)$1;
    const V *c = (const V *)(p + {floats_off});
    st->exp_lines = c; c += 4;
    st->gelu_curve = c; c += 4;
    st->silu_curve = c; c += 4;
    for (int s = 0; s < 2; s++) {{ st->empty[s] = c; c += BIG_CT; }}
    for (int s = 0; s < 3; s++) {{ st->steps[s] = c; c += 16; }}
    for (int s = 0; s < 2; s++) {{
      st->inverse_step[s] = c; c += 16;
      for (int k = 0; k < 3; k++) {{
        BigEncoder *e = &st->encoder[s][k];
        e->inputs = k ? 2 : 200;
        e->A = c; c += e->inputs * 16;
        e->a = c; c += 16;
        e->B = c; c += BIG_FEATURE * 16;
      }}
    }}
    uint8_t *mem = base + 524288;
    for (int i = 0; i < 5; i++) {{ st->frames[i] = mem; mem += BIG_CAMERA; }}
    st->history[0] = (V *)mem; mem += BIG_HISTORY * 32768;
    st->history[1] = (V *)mem; mem += BIG_HISTORY * 32768 + 65536;
    st->known = (V *)mem;
    for (int i = 0; i < 16; i++)
      for (int j = 0; j < 32; j++)
        for (int s = 0; s < 2; s++) ((uint16_t *)&st->diagonal[i])[2 * j + s] = (j <= 2 * i + s) ? 0xffff : 0;
    for (int s = 0; s < 2; s++)
      for (int f = 0; f < BIG_HISTORY; f++)
        for (int ct = 0; ct < BIG_CT; ct++)
          for (int i = 0; i < 16; i++) st->history[s][(f * BIG_CT + ct) * 16 + i] = st->empty[s][ct];
    for (int i = 0; i < 5; i++)
      for (int k = 0; k < BIG_CAMERA / 128; k++) ((V *)st->frames[i])[k] = Q6_V_vzero();
    st->now = 0; st->at = 0; st->known_for = -1;
    st->encoded = 0; st->guessed_once = 0; st->next_kept = 0;
    for (int k = 0; k < 132; k++) for (int i = 0; i < 8; i++) st->desires[k][i] = 0.0f;
    for (int k = 0; k < BIG_KEPT; k++) st->kept[k].valid = 0;
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

def big_begin_frame(state:Tensor, params:Tensor, chunks:Tensor, table_run:Tensor, pixels:Tensor, controls:Tensor, run_count:int) -> Tensor:
  """Start a BigDriving frame: prime 5x66KB DMA stream, launch overlapped desire encoder, copy incoming camera frame into ring."""
  fxn = dsp_kernel(
    f"big_begin_frame_{run_count}",
    toplevel=BIG_ENCODE_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    for (int i = 0; i < BIG_RING_B; i++) st->busy[i] = 0;
    for (int i = 0; i < BIG_LOWS; i++) st->low_busy[i] = 0;
    st->M.base = (V *)dsp_ctx->vtcm;
    st->stream.vtcm = dsp_ctx->vtcm + (2048 - BIG_SLOTS * 66) * 1024;
    st->A.gelu_lines = (V *)st->stream.vtcm - 2;
    st->stream.base = (const uint8_t *)$2;
    st->stream.list = (const uint32_t *)$3;
    st->stream.count = {run_count};

    uint8_t *const newest = st->frames[st->at];
    const uint8_t *old = st->frames[(st->at + 1) % 5];
    for (int i = 0; i < 24; i++) st->planes[i] = ((i / 6) & 1 ? newest : old) + ((i / 12) * 6 + i % 6) * 32768;

    DspJob g = {{0}}; g.z = st->A.gelu_lines - 2; g.p = (const uint8_t *)$1; g.n = 4;
    dsp_ctx->finish(dsp_ctx->post(big_params_copy_task, &g, 1, 0, 0, 0, -1));

    DspJob e = {{0}}; e.x = st; e.p = $5;
    st->encoding_gid = dsp_ctx->post(big_encode_task, &e, 1, 0, 0, 0, -1);
    big_stream_start(st);

    DspJob c = {{0}}; c.x = $4; c.z = newest;
    dsp_ctx->finish(dsp_ctx->post(big_camera_task, &c, 12, 1, 0, 0, -1));
    st->at = (st->at + 1) % 5;
""",
  )
  return Tensor.custom_kernel(state, params, chunks, table_run, pixels, controls, fxn=fxn)[0]

def convnext_stem(state:Tensor, params:Tensor, param_off:int) -> Tensor:
  """ConvNeXt-XL stem: 24-plane 4x4 patchify + HMX 24->8 + LayerNorm + residual scale in VTCM."""
  fxn = dsp_kernel(
    f"convnext_stem_{param_off}",
    toplevel=BIG_STEM_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    const uint8_t *cur = (const uint8_t *)$1 + {param_off};
    const BigNormParams *p = (const BigNormParams *)big_take(&cur, 128 + 16 * 128);
    const V *scale = (const V *)big_take(&cur, 16 * 128);
    st->M.x = st->M.base;
    V *in = st->M.x + 1024 * BIG_KB;
    int made[18];
    DspJob j = {{0}};
    for (int b = 0; b < 2; b++) {{
      j.band = b; j.z = in + (b & 1) * 192 * BIG_KB;
      made[b] = dsp_ctx->post(big_pixels_task, &j, 4, 0, 0, 0, -1);
    }}
    for (int b = 0; b < 16; b++) {{
      dsp_ctx->finish(made[b]);
      const BigPlace q = {{ (uint8_t *)(in + (b & 1) * 192 * BIG_KB), 24 * 2048, (uint8_t *)(st->M.x + b * 64 * BIG_KB), 2048, 8 * 2048, 0, 0, 0, 0, 0 }};
      big_product(dsp_ctx, st, &q, 24, 8, 4);
      if (b + 2 < 16) {{
        j.band = b + 2; j.z = in + (b & 1) * 192 * BIG_KB;
        made[b + 2] = dsp_ctx->post(big_pixels_task, &j, 4, 0, 0, 0, -1);
      }}
    }}
    DspJob n = {{0}}; n.p = p; n.q = scale;
    dsp_ctx->finish(dsp_ctx->post(big_stem_norm_task, &n, 64, 0, 0, 0, -1));
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

def convnext_banded_stage(state:Tensor, params:Tensor, stage:int, param_off:int) -> Tensor:
  """Banded ConvNeXt-XL stage (stage 0: 32x64 16-bit 16 bands; stage 1: 16x32 8-bit 4 bands + stream_grow)."""
  assert stage in (0, 1)
  grow_code = "big_stream_grow(st, 1);" if stage == 1 else ""
  fxn = dsp_kernel(
    f"convnext_banded_s{stage}_{param_off}",
    toplevel=BIG_STAGE_HELPER_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    {grow_code}
    const uint8_t *cur = (const uint8_t *)$1 + {param_off};
    const int s = {stage};
    const int nc = 8 << s, height = 32 >> s, width = 64 >> s, bands = s ? 4 : 16, rows = height / bands, reach = s ? 1 : 2, ahead = s ? 3 : 4;
    const int hidden = 4 * nc, all = 3 * bands, two = !s;
    const BigGeluTile *p[3]; const BigNormParams *n[3]; const V *f[3];
    int filtered[64], ready[64], summed[64], last = -1;
    for (int b = 0; b < 3; b++) p[b] = big_block_params(&cur, nc, &n[b], &f[b]);
    big_vision_plan(st, nc, height * width / 32, 16, 4);
    V *low = st->M.fi;
    for (int made = 0, B = 0; B < all; B++) {{
      const int k = B / bands, b = B % bands;
      int lim = !B ? (3 < bands - 1 ? 3 : bands - 1) : -1;
      for (; lim >= 0 && made < all && made <= lim; made++) {{
        const int c = made % bands, before = c + reach < bands ? c + reach : bands - 1;
        DspJob d = {{0}};
        d.z = st->M.z + (made % 4) * 4 * nc * 16; d.q = f[made / bands]; d.tiles = nc; d.n = nc; d.height = height; d.width = width; d.band = c; d.per = rows;
        filtered[made] = dsp_ctx->post(big_filter_task, &d, nc, 0, 0, 0, made >= bands ? summed[made - c - bands + before] : -1);
        d.p = n[made / bands]; d.q = 0;
        ready[made] = dsp_ctx->post(big_norm_task, &d, 4, 0, 0, 0, filtered[made]);
      }}
      dsp_ctx->finish(ready[B]);
      DspJob g = {{0}}; g.h = st->M.h; g.p = p[k]; g.q = low; g.hidden = hidden; g.sites = 4; g.per = 4;
      const int smooth = dsp_ctx->post(two ? big_gelu2_task : big_gelu_task, &g, nc, 1, dsp_load_acquire(dsp_ctx->tiles_done) + 4, 4, -1);
      BigPlace one = {{ (uint8_t *)(st->M.z + (B % 4) * 4 * nc * 16), nc * 2048, (uint8_t *)st->M.h, 2048, hidden * 2048, 0, 0, 0, 0, 0 }};
      BigPlace sum = {{ (uint8_t *)st->M.h, hidden * 2048, (uint8_t *)st->M.b, 4 * 2048, 2048, BIG_RING_B, st->busy, 0, 0, 0 }};
      if (two) {{ one.low = sum.low = (uint8_t *)low; one.low_ring = sum.low_ring = BIG_LOWS; one.low_busy = sum.low_busy = st->low_busy; }}
      big_product(dsp_ctx, st, &one, nc, hidden, 4);
      DspJob u = {{0}}; u.x = st->M.x + b * 4 * nc * 16; u.b = st->M.b; u.q = low; u.sites = 4; u.tiles = nc;
      last = summed[B] = dsp_ctx->post(two ? big_update2_task : big_update_task, &u, nc, 1, dsp_load_acquire(dsp_ctx->tiles_done) + 1, 1,
                                       filtered[b + reach < bands ? B + reach : B - b + bands - 1]);
      for (; made < all && made <= B + ahead; made++) {{
        const int c = made % bands, before = c + reach < bands ? c + reach : bands - 1;
        DspJob d = {{0}};
        d.z = st->M.z + (made % 4) * 4 * nc * 16; d.q = f[made / bands]; d.tiles = nc; d.n = nc; d.height = height; d.width = width; d.band = c; d.per = rows;
        filtered[made] = dsp_ctx->post(big_filter_task, &d, nc, 0, 0, 0, made >= bands ? summed[made - c - bands + before] : -1);
        d.p = n[made / bands]; d.q = 0;
        ready[made] = dsp_ctx->post(big_norm_task, &d, 4, 0, 0, 0, filtered[made]);
      }}
      dsp_ctx->finish(smooth);
      big_product(dsp_ctx, st, &sum, hidden, nc, 4);
    }}
    dsp_ctx->finish(last);
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

def convnext_downsample(state:Tensor, params:Tensor, stage:int, param_off:int) -> Tensor:
  """ConvNeXt-XL 2x2 strided downsample into stage 1, 2, or 3 (LayerNorm -> 2x2 patchify -> HMX -> sign flip)."""
  assert stage in (1, 2, 3)
  fxn = dsp_kernel(
    f"convnext_ds_s{stage}_{param_off}",
    toplevel=BIG_DOWNSAMPLE_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    const uint8_t *cur = (const uint8_t *)$1 + {param_off};
    const int stage = {stage};
    const int nc = 4 << stage, height = 64 >> stage, width = 128 >> stage, sites = stage == 3 ? 1 : 4, bands = stage == 1 ? 4 : 1;
    const int inputs = stage == 3 ? 4 * nc : 8 * nc;
    const BigNormParams *p = (const BigNormParams *)big_take(&cur, 128 + 2 * nc * 128);
    DspJob j = {{0}}; j.p = p; j.tiles = nc; j.height = height; j.width = width; j.sites = sites; j.n = 2 * nc; j.hidden = inputs;
    int last = dsp_ctx->post(big_norm_x_task, &j, height * width / 32, 0, 0, 0, -1);
    V *in = st->M.x + height * width * nc / 2, *out = bands > 1 ? in + sites * inputs * 16 : st->M.x;
    for (int b = 0; b < bands; b++) {{
      j.band = b; j.z = in;
      dsp_ctx->finish(dsp_ctx->post(big_patches_task, &j, sites, 0, 0, 0, last));
      const BigPlace q = {{ (uint8_t *)in, inputs * 2048, (uint8_t *)out, 2048, 2 * nc * 2048, 0, 0, 0, 0, 0 }};
      big_product(dsp_ctx, st, &q, inputs, 2 * nc, sites);
      j.b = out; j.x = st->M.x + b * sites * 2 * nc * 16;
      last = dsp_ctx->post(big_flip_task, &j, sites, 0, 0, 0, -1);
      if (b + 1 < bands) dsp_ctx->finish(last);
    }}
    dsp_ctx->finish(last);
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

def convnext_stage(state:Tensor, params:Tensor, stage:int, depth:int, param_off:int) -> Tensor:
  """Unbanded INT8 ConvNeXt-XL stage (stage 2: 27 blocks 8x16x1024; stage 3: 3 blocks 4x8x2048) with fused residual+depthwise."""
  assert stage in (2, 3)
  fxn = dsp_kernel(
    f"convnext_stage_s{stage}_d{depth}_{param_off}",
    toplevel=BIG_STAGE_HELPER_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    const uint8_t *cur = (const uint8_t *)$1 + {param_off};
    const int s = {stage}, count = {depth};
    const int nc = 8 << s, hidden = 4 * nc, height = 32 >> s, width = 64 >> s, sites = height * width / 32;
    const BigGeluTile *p; const BigNormParams *n, *nn; const V *f;
    const uint8_t *here = cur;
    big_block_params(&cur, nc, &n, &f);
    cur = here;
    big_vision_plan(st, nc, sites, sites, sites);
    DspJob j = {{0}}; j.z = st->M.z; j.q = f; j.tiles = nc; j.n = nc; j.height = height; j.width = width;
    int ready = dsp_ctx->post(big_filter_task, &j, nc, 0, 0, 0, -1);
    for (int b = 0; b < count; b++) {{
      p = big_block_params(&cur, nc, &n, &f);
      const V *next = 0;
      DspJob c = {{0}}; c.z = st->M.fi; c.p = n->fi; c.n = 2 * nc;
      ready = dsp_ctx->post(big_params_task, &c, 1, 0, 0, 0, ready);
      DspJob nj = {{0}}; nj.z = st->M.z; nj.p = n; nj.q = st->M.fi; nj.tiles = nc; nj.n = nc;
      ready = dsp_ctx->post(big_norm_task, &nj, sites, 0, 0, 0, ready);
      if (b + 1 < count) {{
        here = cur;
        big_block_params(&cur, nc, &nn, &next);
        cur = here;
        big_fetch(next, 2 * BIG_FILTER * 128);
      }}
      dsp_ctx->finish(ready);
      DspJob g = {{0}}; g.h = st->M.h; g.p = p; g.hidden = hidden; g.sites = sites; g.per = (s == 3) ? 8 : 4;
      const int smooth = dsp_ctx->post(big_gelu_task, &g, hidden / g.per, 1, dsp_load_acquire(dsp_ctx->tiles_done) + g.per, g.per, -1);
      const BigPlace one = {{ (uint8_t *)st->M.z, nc * 2048, (uint8_t *)st->M.h, 2048, hidden * 2048, 0, 0, 0, 0, 0 }};
      big_product(dsp_ctx, st, &one, nc, hidden, sites);
      DspJob u = {{0}}; u.x = st->M.x; u.z = st->M.z; u.b = st->M.b; u.q = next; u.sites = sites; u.tiles = nc; u.n = nc; u.height = height; u.width = width;
      ready = dsp_ctx->post(next ? big_update_filter_task : big_update_task, &u, nc, 1, dsp_load_acquire(dsp_ctx->tiles_done) + 1, 1, -1);
      dsp_ctx->finish(smooth);
      const BigPlace two = {{ (uint8_t *)st->M.h, hidden * 2048, (uint8_t *)st->M.b, sites * 2048, 2048, BIG_RING_B, st->busy, 0, 0, 0 }};
      big_product(dsp_ctx, st, &two, hidden, nc, sites);
    }}
    dsp_ctx->finish(ready);
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

def convnext_head_pool(state:Tensor, params:Tensor, norm_off:int) -> Tensor:
  """ConvNeXt head norm + 2048->512 HMX projection, join desire encoder, set up temporal VTCM plan & prefetch cached KV."""
  fxn = dsp_kernel(
    f"convnext_head_pool_{norm_off}",
    toplevel=BIG_TEMPORAL_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    const uint8_t *cur = (const uint8_t *)$1 + {norm_off};
    const BigNormParams *p = (const BigNormParams *)big_take(&cur, 128 + 128 * 128);
    st->M.z = st->M.x + 128 * BIG_KB;
    V *out = st->M.z + 256 * BIG_KB;
    DspJob c = {{0}}; c.z = st->M.z; c.p = st->M.x; c.n = 64 * 16;
    int ready = dsp_ctx->post(big_params_task, &c, 1, 0, 0, 0, -1);
    DspJob j = {{0}}; j.z = st->M.z; j.p = p; j.q = 0; j.tiles = 64; j.n = 128;
    dsp_ctx->finish(dsp_ctx->post(big_norm_task, &j, 1, 0, 0, 0, ready));
    const BigPlace q = {{ (uint8_t *)st->M.z, 128 * 2048, (uint8_t *)out, 2048, 0, 0, 0, 0, 0, 0 }};
    big_product(dsp_ctx, st, &q, 128, 16, 1);

    dsp_ctx->finish(st->encoding_gid);
    st->now = (st->now + 1) % BIG_HISTORY;
    const int fast = (st->known_for == st->now);
    if (fast) big_newest_plan(st);
    else big_policy_plan(st);

    DspJob ct = {{0}}; ct.z = st->features; ct.x = out;
    dsp_ctx->finish(dsp_ctx->post(big_constants_task, &ct, 1, 0, 0, 0, st->encoding_gid));
    if (fast) {{ big_load_set(st, 0); big_load_set(st, 1); }}
    DspJob v = {{0}}; v.z = st->mean; v.x = st->features; v.p = st->steps[0]; v.n = 0;
    dsp_ctx->post(big_values_task, &v, 1, 0, 0, 0, -1);
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

def temporal_transformer(state:Tensor, params:Tensor, side:int, param_off:int) -> Tensor:
  """4-layer causal Temporal Transformer (side 0: off-policy, side 1: on-policy) with 2x token MLP summarizer and KV cache fast path."""
  assert side in (0, 1)
  fxn = dsp_kernel(
    f"temporal_transformer_s{side}_{param_off}",
    toplevel=BIG_TEMPORAL_C,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    const int side = {side};
    const uint8_t *cur = (const uint8_t *)$1 + {param_off};
    V *f = st->A.summary, *n = st->A.summary + 32 * BIG_KB;
    DspJob c = {{0}}; c.z = f; c.x = st->features; c.n = 256;
    dsp_ctx->finish(dsp_ctx->post(big_store_task, &c, 1, 0, 0, 0, -1));
    big_token_mlp(dsp_ctx, st, &cur, f, n, n + 32 * BIG_KB, n + 96 * BIG_KB, 1);
    big_token_mlp(dsp_ctx, st, &cur, f, n, n + 32 * BIG_KB, n + 96 * BIG_KB, 1);
    DspJob k = {{0}}; k.z = st->history[side] + st->now * 256; k.x = f; k.n = 256;
    dsp_ctx->finish(dsp_ctx->post(big_store_task, &k, 1, 0, 0, 0, -1));

    const V *scale = (const V *)big_take(&cur, BIG_CT * 128);
    const V *pos = (const V *)big_take(&cur, BIG_FRAMES * 256 * 128);
    const int newest = (st->known_for == st->now), first = newest ? BIG_OLD : 0;
    DspJob t = {{0}}; t.p = scale; t.q = pos; t.b = st->encodings; t.n = side; t.per = st->now; t.band = first;
    dsp_ctx->finish(dsp_ctx->post(big_tokens_in_task, &t, BIG_FRAMES - first, 0, 0, 0, -1));
    for (int l = 0; l < 4; l++) {{
      const int q0 = (l == 3) ? BIG_OLD : first, L = side * 4 + l;
      if (newest) big_use_set(st, L % 2);
      big_attention(dsp_ctx, st, &cur, q0, BIG_FRAMES, first, BIG_FRAMES, 0, newest ? &st->sets[L % 2].d : 0);
      if (newest) big_load_set(st, L + 2);
      big_token_mlp(dsp_ctx, st, &cur, st->A.x + q0 * 256, st->A.n + q0 * 256, st->A.h, st->A.b, BIG_FRAMES - q0);
    }}
    DspJob tv = {{0}}; tv.z = st->state_vec[side]; tv.x = st->A.x + (BIG_FRAMES - 1) * 256; tv.p = st->steps[1 + side]; tv.n = 1;
    dsp_ctx->finish(dsp_ctx->post(big_values_task, &tv, 1, 0, 0, 0, -1));
""",
  )
  return Tensor.custom_kernel(state, params, fxn=fxn)[0]

# ***** Single-Precision Policy Heads (FLAG_NEED_HVX, 1x mode transition after temporal_transformer) *****

def big_extract_features(state:Tensor, params:Tensor, head_base_off:int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
  """Expose (mean[512], off_state[512], on_state[512]) float32 Tensors and reset head parameter cursor."""
  mean = Tensor.empty(512, dtype=dtypes.float, device=state.device)
  off = Tensor.empty(512, dtype=dtypes.float, device=state.device)
  on = Tensor.empty(512, dtype=dtypes.float, device=state.device)
  fxn = dsp_kernel(
    f"big_extract_features_{head_base_off}",
    toplevel=BIG_STATE_C,
    body=f"""
    BigState *st = (BigState *)$3;
    st->head_cursor = (const float *)((const uint8_t *)$4 + {head_base_off});
    for (int i = 0; i < 16; i++) {{
      ((V *)$0)[i] = ((const V *)st->mean)[i];
      ((V *)$1)[i] = ((const V *)st->state_vec[0])[i];
      ((V *)$2)[i] = ((const V *)st->state_vec[1])[i];
    }}
""",
  )
  res = Tensor.custom_kernel(mean, off, on, state, params, fxn=fxn)
  return res[0], res[1], res[2], res[3]

def big_head_mlp(x:Tensor, state:Tensor) -> tuple[Tensor, Tensor]:
  """Policy head residual MLP: y = x + proj_8b(gelu(fc_8b(layernorm(x))) * scale). One shared .so for all 8 MLPs."""
  y = Tensor.empty(512, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    "big_head_mlp",
    toplevel=BIG_HEAD_F32_C,
    body="""
    BigState *st = (BigState *)$2;
    const V *norm_p = (const V *)st->head_cursor; st->head_cursor += 1024;
    const V *scale_p = (const V *)st->head_cursor; st->head_cursor += 1024;
    static float small[512] __attribute__((aligned(128)));
    static float wide[1024] __attribute__((aligned(128)));
    big_f32_normalize(dsp_ctx, (const V *)$1, (V *)small, 16, norm_p);
    big_f32_matrix(dsp_ctx, st, small, wide, 512, 1024, 1);
    hvx_rectify_buf((const V *)wide, (V *)wide, 32, st->gelu_curve);
    for (int i = 0; i < 32; i++) ((V *)wide)[i] = mulf(((V *)wide)[i], scale_p[i]);
    big_f32_matrix(dsp_ctx, st, wide, small, 1024, 512, 1);
    for (int i = 0; i < 16; i++) ((V *)$0)[i] = addf(((const V *)$1)[i], ((const V *)small)[i]);
""",
  )
  res = Tensor.custom_kernel(y, x, state, fxn=fxn)
  return res[0], res[2]

def big_head_linear(x:Tensor, state:Tensor, out_dim:int, scaled:bool=False) -> tuple[Tensor, Tensor]:
  """Policy head 16-bit streamed float32 linear projection (+ optional scalar scale from head_cursor)."""
  out = Tensor.empty(out_dim, dtype=dtypes.float, device=x.device)
  scale_code = ""
  if scaled:
    scale_code = f"""
    const float *sc = st->head_cursor; st->head_cursor += {out_dim};
    for (int i = 0; i < {out_dim}; i++) ((float *)$0)[i] *= sc[i];
"""
  fxn = dsp_kernel(
    f"big_head_lin_{out_dim}_{'s' if scaled else 'n'}",
    toplevel=BIG_HEAD_F32_C,
    body=f"""
    BigState *st = (BigState *)$2;
    big_f32_matrix(dsp_ctx, st, (const float *)$1, (float *)$0, 512, {out_dim}, 2);
    {scale_code}
""",
  )
  res = Tensor.custom_kernel(out, x, state, fxn=fxn)
  return res[0], res[2]

def big_pack_outputs(lanes_etc:Tensor, pose:Tensor, plan:Tensor, lead:Tensor,
                     lead_prob:Tensor, desire_st:Tensor, action:Tensor, state:Tensor) -> Tensor:
  """Pack the 7 policy head tensors into openpilot's 2066-float output vector and verify stream drain."""
  out = Tensor.empty(2066, dtype=dtypes.float, device=lanes_etc.device)
  fxn = dsp_kernel(
    "big_pack_outputs",
    toplevel=BIG_STATE_C,
    body="""
    float *o = (float *)$0;
    const float *lanes = (const float *)$1, *pose = (const float *)$2, *plan = (const float *)$3;
    const float *lead = (const float *)$4, *lprob = (const float *)$5, *dst = (const float *)$6, *act = (const float *)$7;
    for (int i = 0; i < 887; i++) o[i] = lanes[i];
    for (int i = 0; i < 12; i++) o[887 + i] = pose[i];
    for (int i = 0; i < 18; i++) o[899 + i] = lanes[887 + i];
    for (int i = 0; i < 990; i++) o[917 + i] = plan[i];
    for (int i = 0; i < 144; i++) o[1907 + i] = lead[i];
    for (int i = 0; i < 3; i++) o[2051 + i] = lprob[i];
    for (int i = 0; i < 8; i++) o[2054 + i] = dst[i];
    for (int i = 0; i < 4; i++) o[2062 + i] = act[i];
    (void)$8;
""",
  )
  return Tensor.custom_kernel(out, lanes_etc, pose, plan, lead, lead_prob, desire_st, action, state, fxn=fxn)[0]

# ***** Inter-frame KV Cache Precomputation (prepare_next) *****

def big_prepare_next(state:Tensor, params:Tensor, chunks:Tensor, table_prep:Tensor, prep_count:int, off_off:int, on_off:int) -> Tensor:
  """Precompute old-frame (0..7) KV caches for both temporal transformers in inter-frame idle time."""
  prep_c = BIG_TEMPORAL_C + BIG_ENCODE_C[len(BIG_STATE_C):]
  fxn = dsp_kernel(
    f"big_prepare_next_{prep_count}",
    toplevel=prep_c,
    multi_hvx=True,
    body=f"""
    BigState *st = (BigState *)$0;
    g_st = st; g_ctx = dsp_ctx;
    st->known_for = -1;
    for (int i = 0; i < BIG_RING_B; i++) st->busy[i] = 0;
    for (int i = 0; i < BIG_LOWS; i++) st->low_busy[i] = 0;
    st->M.base = (V *)dsp_ctx->vtcm;
    st->stream.vtcm = dsp_ctx->vtcm + (2048 - BIG_SLOTS * 66) * 1024;
    st->A.gelu_lines = (V *)st->stream.vtcm - 2;
    st->stream.base = (const uint8_t *)$2;
    st->stream.list = (const uint32_t *)$3;
    st->stream.count = {prep_count};

    DspJob g = {{0}}; g.z = st->A.gelu_lines - 2; g.p = (const uint8_t *)$1; g.n = 4;
    dsp_ctx->finish(dsp_ctx->post(big_params_copy_task, &g, 1, 0, 0, 0, -1));

    DspJob e = {{0}}; e.x = st;
    const int guess = dsp_ctx->post(big_guess_task, &e, 1, 0, 0, 0, -1);
    big_stream_start(st);
    big_policy_plan(st);
    DspJob c = {{0}}; c.z = 0;
    dsp_ctx->finish(dsp_ctx->post(big_constants_task, &c, 1, 0, 0, 0, guess));

    const int skip_mlps = 2 * (128 + 2 * BIG_CT * 128 + 2 * BIG_CT * (int)sizeof(BigGeluTile));
    for (int side = 0; side < 2; side++) {{
      const uint8_t *cur = (const uint8_t *)$1 + (side ? {on_off} : {off_off});
      big_take(&cur, skip_mlps);
      const V *scale = (const V *)big_take(&cur, BIG_CT * 128);
      const V *pos = (const V *)big_take(&cur, BIG_FRAMES * 256 * 128);
      DspJob t = {{0}}; t.p = scale; t.q = pos; t.b = st->guessed; t.n = side; t.per = st->now + 1; t.band = 0;
      dsp_ctx->finish(dsp_ctx->post(big_tokens_in_task, &t, BIG_OLD, 0, 0, 0, -1));
      for (int l = 0; l < 4; l++) {{
        V *keep = st->known + (side * 4 + l) * BIG_KEEP;
        big_attention(dsp_ctx, st, &cur, 0, (l == 3) ? 0 : BIG_OLD, 0, BIG_OLD, keep, 0);
        if (l < 3) big_token_mlp(dsp_ctx, st, &cur, st->A.x, st->A.n, st->A.h, st->A.b, BIG_OLD);
      }}
    }}
    big_stream_stop(dsp_ctx, st);
    if (!dsp_load_acquire(dsp_ctx->dead) && st->stream.used == st->stream.count) st->known_for = (st->now + 1) % BIG_HISTORY;
""",
  )
  return Tensor.custom_kernel(state, params, chunks, table_prep, fxn=fxn)[0]
