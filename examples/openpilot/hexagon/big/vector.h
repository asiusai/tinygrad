// Vector kernels of the big model. Tensors: tiles of 32 sites x 32 channels, 16 vectors per tile, vector site/2, halfword channel*2 + site%2.
// A tensor is [site tile][channel tile][16]. The matrix engine reads and writes codes + 32768. All others are signed codes.
#pragma once
#include "basics.h"
#define XOR Q6_V_vxor_VV
static inline V splat(int h) { return Q6_Vh_vsplat_R(h); }
static __attribute__((noinline)) void copy(V *restrict d, const V *restrict s, int n) {
  for (int i = 0; i < n; i++) d[i] = s[i];
}
static inline void fetch(const void *p, int bytes) { Q6_l2fetch_AP((void *)p, ((uint64_t)128 << 32) | (128u << 16) | ((bytes + 127) / 128)); }
static inline V low_part(V d) { return Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh_sat(d, splat(128)), 8); }  // the code / 256, for 16-bit weights

// ***** gelu *****
// gelu(x) = max(x, 0) - h(|x|). Input 2^-p and output 2^-po per code. The table has 64 lines of h on 0..4.
typedef struct {
  int shift, limit, size, zero, up, down, spare[2];
} GeluTile;  // up: po - p. down: multiplier 2^(15 + po - p) when that is negative, or 0
static V *gelu_lines;  // base and slope, in VTCM
static inline VV lookup(V index, V table) {
  VV r = Q6_Wh_vlut16_VbVhR(index, table, 0);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 1);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 2);
  return Q6_Wh_vlut16or_WhVbVhR(r, index, table, 3);
}
// x: one tile in each of `sites` site tiles, stride vectors apart.
// Four vectors at a time: each result needs a long chain of instructions, and the vector unit can work on several chains. more: the pass with the low weight
// bytes, or 0
static inline __attribute__((always_inline)) void gelu_loop(V *restrict x, int stride, int sites, const GeluTile *g, const V *lines, const V *restrict more,
                                                            int falls) {
  const V sign = SIGN, c0 = lines[0], c1 = lines[1], limit = splat(g->limit), zero = splat(g->zero), part = splat(511);
  const int shift = g->shift, size = g->size * 0x10001, up = falls ? g->down * 0x10001 : g->up;
#define EACH(m) m(0) m(1) m(2) m(3)
#define IN(k) V a##k = x[i + k];
#define ADD_LOW(k) a##k = Q6_Vuh_vadd_VuhVuh_sat(a##k, more[k]);
#define SPLIT(k)          \
  a##k = XOR(a##k, sign); \
  V u##k = Q6_Vh_vasl_VhR(Q6_Vh_vmin_VhVh(Q6_Vh_vabs_Vh_sat(a##k), limit), shift);
#define PLACE(k)                            \
  const V n##k = Q6_Vuh_vlsr_VuhR(u##k, 9); \
  u##k = Q6_Vh_vasl_VhR(Q6_V_vand_VV(u##k, part), 6); /* the line, and the position on it */
#define RISE(k)                               \
  a##k = Q6_Vh_vmax_VhVh(a##k, Q6_V_vzero()); \
  a##k = falls ? Q6_Vh_vmpy_VhRh_s1_rnd_sat(a##k, up) : Q6_Vh_vasl_VhR(a##k, up);
  for (int t = 0; t < sites; t++, x += stride) {
    for (int i = 0; i < 16; i += 4) {
      EACH(IN) if (more) { EACH(ADD_LOW) more += 4; }
      EACH(SPLIT) EACH(PLACE) const V index = Q6_Vb_vshuffe_VbVb(n1, n0), index2 = Q6_Vb_vshuffe_VbVb(n3, n2);
      const VV b01 = lookup(index, c0), s01 = lookup(index, c1), b23 = lookup(index2, c0), s23 = lookup(index2, c1);
      V h0 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(b01), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(s01), u0)),
        h1 = Q6_Vh_vadd_VhVh(Q6_V_hi_W(b01), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(s01), u1));
      V h2 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(b23), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(s23), u2)),
        h3 = Q6_Vh_vadd_VhVh(Q6_V_hi_W(b23), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(s23), u3));
      EACH(RISE)
#define OUT(k)                                                          \
  h##k = Q6_Vh_vsub_VhVh(zero, Q6_Vh_vmpy_VhRh_s1_rnd_sat(h##k, size)); \
  h##k = Q6_Vuh_vadd_VuhVuh_sat(a##k, h##k);                            \
  x[i + k] = h##k;
      EACH(OUT)
    }
  }
}
static __attribute__((noinline)) void gelu_up(V *x, int stride, int sites, const GeluTile *g, const V *lines) { gelu_loop(x, stride, sites, g, lines, 0, 0); }
static __attribute__((noinline)) void gelu_down(V *x, int stride, int sites, const GeluTile *g, const V *lines) { gelu_loop(x, stride, sites, g, lines, 0, 1); }
static __attribute__((noinline)) void gelu_up2(V *x, int stride, int sites, const GeluTile *g, const V *lines, const V *more) {
  gelu_loop(x, stride, sites, g, lines, more, 0);
}
static __attribute__((noinline)) void gelu_down2(V *x, int stride, int sites, const GeluTile *g, const V *lines, const V *more) {
  gelu_loop(x, stride, sites, g, lines, more, 1);
}
static void gelu_tile(V *x, int stride, int sites, const GeluTile *g, const V *lines) {
  if (g->down) gelu_down(x, stride, sites, g, lines);
  else gelu_up(x, stride, sites, g, lines);
}
static void gelu_tile2(V *x, int stride, int sites, const GeluTile *g, const V *lines, const V *more) {
  if (g->down) gelu_down2(x, stride, sites, g, lines, more);
  else gelu_up2(x, stride, sites, g, lines, more);
}

// ***** depthwise 7 x 7 *****
// Parameters of 32 channels: 7 rows x 4 vectors of halfword pairs for an even site, {0 w0}{w1 w2}{w3 w4}{w5 w6}. Then the bias and the shift as words.
enum { FILTER = 30, SCRATCH = 128 };  // scratch of a worker: the accumulators of 64 vectors of sites
#define TURN(value)                                \
  do {                                             \
    const V g = value;                             \
    V even = q[0], odd = q[1];                     \
    even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, a, w0); \
    odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, b, o0);   \
    even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, b, w1); \
    odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, d, o1);   \
    even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, d, w2); \
    odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, e, o2);   \
    even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, e, w3); \
    odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, g, o3);   \
    q[0] = even;                                   \
    q[1] = odd;                                    \
    q += 2;                                        \
    a = b;                                         \
    b = d;                                         \
    d = e;                                         \
    e = g;                                         \
  } while (0)
// One filter row on the output rows row0..row1-1. x: the channel tile at the first site
static __attribute__((noinline)) void filter_pass(const V *x, int stride, V *restrict acc, const V *w, int height, int cols, int row0, int row1, int shift) {
  const V none = Q6_V_vzero(), w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const V o0 = Q6_Vh_vshuffe_VhVh(w1, Q6_Vuw_vlsr_VuwR(w0, 16)), o1 = Q6_Vh_vshuffe_VhVh(w2, Q6_Vuw_vlsr_VuwR(w1, 16)),
          o2 = Q6_Vh_vshuffe_VhVh(w3, Q6_Vuw_vlsr_VuwR(w2, 16)), o3 = Q6_Vuw_vlsr_VuwR(w3, 16);
  for (int y = row0; y < row1; y++) {
    const int k = y + shift, n = cols < 16 ? cols : 16;
    if (k < 0 || k >= height) continue;
    V *restrict q = acc + (y - row0) * 2 * cols;
    const V *restrict p = x + ((k * cols) >> 4) * stride + ((k * cols) & 15);
    V a = none, b = none, d = p[0], e = p[1];
    for (int left = cols; left; left -= n) {  // a row has one or two tiles
      const V *restrict r = p + 2;
      for (int i = 0; i < n - 2; i++) TURN(*r++);
      p += stride;
      if (left > n) {
        TURN(p[0]);
        TURN(p[1]);
      } else {
        TURN(none);
        TURN(none);
      }
    }
  }
}
// Rows row0..row1-1 of the filtered channel tile. z: the channel tile at the first output site
static __attribute__((noinline)) void depthwise_rows(V *acc, const V *x, int x_stride, V *z, int z_stride, const V *params, int height, int width, int row0,
                                                     int row1) {
  const int cols = width / 2, block = 64 / cols;
  const V bias = params[28], shift = params[29];
  for (int y = row0; y < row1; y += block) {
    const int end = y + block < row1 ? y + block : row1, count = (end - y) * cols;
    for (int i = 0; i < 2 * count; i++) acc[i] = bias;
    for (int r = 0; r < 7; r++) filter_pass(x, x_stride, acc, params + 4 * r, height, cols, y, end, r - 3);
    for (int i = 0, s = (y - row0) * cols; i < count; i++, s++)
      z[(s >> 4) * z_stride + (s & 15)] = Q6_Vh_vsat_VwVw(Q6_Vw_vasr_VwVw(acc[2 * i + 1], shift), Q6_Vw_vasr_VwVw(acc[2 * i], shift));
  }
}

// ***** layer norm *****
// out = (d * G + M * I) >> R. G and M belong to a site, f and I to a channel.
typedef struct {
  float inverse, eps, gain, offset;
  int shift, spare[27];
  V fi[];
} NormParams;  // per channel tile: f, then I
static inline float root(float x) {  // 1 / sqrt(x) with ordinary single-precision operations: the same bits on a PC. Error below 1e-5
  union {
    float f;
    int i;
  } u = {.f = x};
  u.i = 0x5f375a86 - (u.i >> 1);
  float y = u.f;
  const float h = 0.5f * x;
  for (int i = 0; i < 2; i++) {
    float t = y * y;
    t = h * t;
    t = 1.5f - t;
    y = y * t;
  }
  return y;
}
static inline int nearest(float x, int limit) {
  int i;
  __asm__("%0=convert_sf2w(%1)" : "=r"(i) : "r"(x));
  return i > limit ? limit : i < -limit ? -limit : i;
}
// One site tile of d, in place or to out. flip: 0x8000 for the matrix engine. extra: vectors to the low parts. ex: number of channel tiles with low parts
static __attribute__((noinline)) void norm_tile(const V *d, V *out, int tiles, const NormParams *p, const V *fi, int flip, int extra, int ex) {
  V sums[16], squares[16];
  int g[32] __attribute__((aligned(128))), o[32] __attribute__((aligned(128)));
  const V change = splat(flip), none = Q6_V_vzero();
  const VV zero = Q6_W_vcombine_VV(none, none);
  for (int i = 0; i < 16; i += 2) {
    VV s1 = zero, s2 = zero, t1 = zero, t2 = zero;
    const V *restrict a = d + i, *restrict f = fi;
    for (int c = 0; c < tiles; c++, a += 16, f += 2) {
      const V h = *f, r = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a[0], h), q = Q6_Vh_vmpy_VhVh_s1_rnd_sat(a[1], h);
      s2 = Q6_Ww_vmpyacc_WwVhVh(s2, r, r);
      t2 = Q6_Ww_vmpyacc_WwVhVh(t2, q, q);
      s1 = Q6_Ww_vaddacc_WwVhVh(s1, r, none);
      t1 = Q6_Ww_vaddacc_WwVhVh(t1, q, none);
    }
#define BOTH(w)                                                    \
  ({                                                               \
    const VV u_ = Q6_W_vshuff_VVR(Q6_V_hi_W(w), Q6_V_lo_W(w), -4); \
    Q6_Vw_vadd_VwVw(Q6_V_lo_W(u_), Q6_V_hi_W(u_));                 \
  })  // pairs: site 2i, site 2i + 1
    sums[i] = BOTH(s1);
    squares[i] = BOTH(s2);
    sums[i + 1] = BOTH(t1);
    squares[i + 1] = BOTH(t2);
  }
  // All 32 sites together
  const V inverse = F(p->inverse), mean = mulf(whole_to_float(pair_sums(sums)), inverse),
          var = addf(subf(mulf(whole_to_float(pair_sums(squares)), inverse), mulf(mean, mean)), F(p->eps)), y = roots(var);
  const V G = nearest_codes(y, p->gain, 32767), O = nearest_codes(mulf(mean, y), -p->offset, 32767);
  *(V *)g = Q6_Vh_vpacke_VwVw(G, G);
  *(V *)o = Q6_Vh_vpacke_VwVw(O, O);  // halfword pairs
  const int R = p->shift;
  for (int i = 0; i < 16; i += 2) {
    const V g0 = Q6_V_vsplat_R(g[i]), o0 = Q6_V_vsplat_R(o[i]), g1 = Q6_V_vsplat_R(g[i + 1]), o1 = Q6_V_vsplat_R(o[i + 1]);
    const V *restrict a = d + i, *restrict f = fi + 1;
    V *restrict y = out + i;
    for (int c = 0; c < tiles; c++, a += 16, f += 2, y += 16) {
      const V I = *f;
      const VV s = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(a[0], g0), o0, I), t = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(a[1], g1), o1, I);
      y[0] = XOR(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(s), Q6_V_lo_W(s), R), change);
      y[1] = XOR(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(t), Q6_V_lo_W(t), R), change);
    }
  }
  for (int i = 0; i < ex * 16; i++) out[extra + i] = XOR(low_part(XOR(out[i], change)), change);
}
