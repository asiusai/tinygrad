// The temporal transformers of the big model. A site is a token: one site tile holds the 32 tokens of one frame, and nine frames are in the window.
// export.py writes the parameters in the order of the calls below.
#pragma once
#include "vision.h"
enum { FRAMES = 9, CT = 16, HEADS = 8 };  // CT: channel tiles of the 512 channels
enum {
  KEYS = FRAMES * HEADS * 32,
  WORDS = HEADS * FRAMES * 2,
  VALUES = HEADS * 2 * 160,
  KEEP = KEYS + WORDS + VALUES,
  OLD = FRAMES - 1
};  // vectors of one layer
typedef struct {
  float eps, gain;
  int shift, spare[29];
  V f[2], b[2];
} HeadNorm;  // the channels of one head: 2 tiles
typedef struct {
  int e, m, b, shift, spare[28];
  HeadNorm q, k;
} ScoreParams;
static const V *exp_lines;
static V *exp_table;  // 2^-f as a polynomial: 4 coefficients
static V diagonal[16];  // the keys that a query may see in its own frame
static struct {
  V *x, *n, *q, *k, *v, *kw, *vw, *p[2], *qe[2], *b, *h, *low;
  uint32_t *bias, *plain;
} A;  // VTCM
static V *summary;
// The weights have 16 bits: the matrix engine makes the high and the low part of the results in two passes. Add them.
static void join_task(const Job *j, int w, int c) {
  const V *l = (const V *)j->q + c % LOWS * j->sites * 16;
  V *x = j->x + c * 16;
  (void)w;
  for (int t = 0; t < j->sites; t++, l += 16, x += CT * 16)
    for (int i = 0; i < 16; i++) x[i] = Q6_Vuh_vadd_VuhVuh_sat(x[i], l[i]);
  STORE(low_busy[c % LOWS], 0);
}
static void policy_plan(void) {
  V *m = M.base;
  A.x = m;
  A.n = A.kw = m + 288 * KB;
  A.q = m + 576 * KB;
  A.k = A.vw = m + 864 * KB;
  A.v = m + 1184 * KB;  // A.k and A.v are the raw keys and values
  A.low = m + 1472 * KB;
  A.p[0] = m + 1184 * KB;
  A.p[1] = A.p[0] + 180 * KB;
  A.qe[0] = A.p[1] + 180 * KB;
  A.qe[1] = A.qe[0] + 36 * KB;
  A.bias = (uint32_t *)(A.qe[1] + 36 * KB);
  A.plain = A.bias + HEADS * FRAMES * 64;
  exp_table = (V *)(A.plain + 64);
  A.h = m + 576 * KB;
  A.b = m + 1152 * KB;  // in the MLP
  summary = m;
}
#define TRI(t) ((t) * ((t) + 1) / 2)  // weights of frame t: t + 1 tiles, then their low parts
static struct {
  V *kw, *vw, *bias;
  Dma d __attribute__((aligned(32)));
} sets[2];  // in the fast path: keys and values of two layers. One is in use while DMA loads the next one
static void use_set(int i) {
  A.kw = sets[i].kw;
  A.vw = sets[i].vw;
  A.bias = (uint32_t *)sets[i].bias;
}
// Only the newest frame has tokens here: the pointers start eight frames earlier.
static void newest_plan(void) {
  V *m = M.base;
  const int old = (FRAMES - 1) * 256;
  A.x = m - old;
  A.n = m + 32 * KB - old;
  A.q = m + 64 * KB - old;
  A.k = m + 96 * KB - old;
  A.v = m + 128 * KB - old;
  for (int i = 0; i < 2; i++) {
    A.p[i] = m + (160 + 36 * i) * KB - 2 * TRI(FRAMES - 1) * 16;
    A.qe[i] = m + (232 + 4 * i) * KB - (FRAMES - 1) * 32;
    sets[i].kw = m + (240 + 628 * i) * KB;
    sets[i].bias = sets[i].kw + KEYS;
    sets[i].vw = sets[i].bias + WORDS;
  }
  A.low = m + 160 * KB;
  A.plain = (uint32_t *)(m + 1496 * KB);
  exp_table = (V *)(A.plain + 64);
  summary = m + 1500 * KB;
  A.h = A.k + old;
  A.b = m + 1500 * KB;  // the MLP needs 64 KB for its hidden tokens
}

// ***** queries, keys and values *****
// Scale the 64 channels of each token and head to the same length. Two tiles, 16 vectors each, signed codes of the matrix engine + 32768 on input.
static inline __attribute__((always_inline)) void head_gains(const V *a, const HeadNorm *p, int gains[32]) {
  const V sign = SIGN, f0 = p->f[0], f1 = p->f[1];
  V sums[16];
  for (int i = 0; i < 16; i++) {
    const V r = Q6_Vh_vmpy_VhVh_s1_rnd_sat(XOR(a[i], sign), f0), s = Q6_Vh_vmpy_VhVh_s1_rnd_sat(XOR(a[16 + i], sign), f1);
    const VV t = Q6_Ww_vmpyacc_WwVhVh(Q6_Ww_vmpy_VhVh(r, r), s, s);
    sums[i] = BOTH(t);
  }
  const V G = nearest_codes(roots(addf(mulf(whole_to_float(pair_sums(sums)), F(1.0f / 64)), F(p->eps))), p->gain, 32767);
  *(V *)gains = Q6_Vh_vpacke_VwVw(G, G);
}
static inline V scaled(V a, int g, int R, V b) {
  const VV t = Q6_Ww_vmpy_VhVh(XOR(a, SIGN), Q6_V_vsplat_R(g));
  return Q6_Vh_vadd_VhVh_sat(Q6_Vh_vasr_VwVwR_rnd_sat(Q6_V_hi_W(t), Q6_V_lo_W(t), R), b);
}
static void query_task(const Job *j, int w, int i) {  // head i % 8 of frame first + i / 8
  const HeadNorm *p = j->p;
  const int t = j->band + i / HEADS;
  V *a = A.q + (t * CT + i % HEADS * 2) * 16;
  int g[32] __attribute__((aligned(128)));
  (void)w;
  head_gains(a, p, g);
  for (int n = 0; n < 2; n++)
    for (int k = 0; k < 16; k++) a[n * 16 + k] = XOR(scaled(a[n * 16 + k], g[k], p->shift, p->b[n]), SIGN);
}
// The keys become weights: 32 tokens are the outputs of a tile, and the 64 channels its inputs. [head][frame]{2 tiles of high bytes, 2 tiles of low bytes}
static void key_task(const Job *j, int w, int i) {
  const ScoreParams *s = j->p;
  const HeadNorm *p = &s->k;
  const int h = i % HEADS, t = j->band + i / HEADS;
  const V *a = A.k + (t * CT + h * 2) * 16;
  V *out = A.kw + (h * FRAMES + t) * 32;
  int g[32] __attribute__((aligned(128)));
  (void)w;
  const V top = splat(32639), half = splat(128), ones = Q6_Vb_vsplat_R(1);
  V sum = Q6_V_vzero();
  head_gains(a, p, g);
  for (int n = 0; n < 2; n++) {
    V x[16], y[16];
    for (int k = 0; k < 16; k++) x[k] = Q6_Vh_vmin_VhVh(scaled(a[n * 16 + k], g[k], p->shift, p->b[n]), top);  // word d: channel d of tokens 2k and 2k + 1
    // 16 x 32 words to 32 x 16: then vector d / 2 has the 32 tokens of channel d, and of channel d + 1
    for (int k = 0; k < 8; k++) {
      VV v = Q6_W_vshuff_VVR(x[k + 8], x[k], -4);
      y[2 * k] = Q6_V_lo_W(v);
      y[2 * k + 1] = Q6_V_hi_W(v);
    }
    for (int k = 0; k < 8; k++) {
      VV v = Q6_W_vshuff_VVR(y[k + 8], y[k], -4);
      x[2 * k] = Q6_V_lo_W(v);
      x[2 * k + 1] = Q6_V_hi_W(v);
    }
    for (int k = 0; k < 8; k++) {
      VV v = Q6_W_vshuff_VVR(x[k + 8], x[k], -4);
      y[2 * k] = Q6_V_lo_W(v);
      y[2 * k + 1] = Q6_V_hi_W(v);
    }
    for (int k = 0; k < 8; k++) {
      VV v = Q6_W_vshuff_VVR(y[k + 8], y[k], -4);
      x[2 * k] = Q6_V_lo_W(v);
      x[2 * k + 1] = Q6_V_hi_W(v);
    }
    for (int d = 0; d < 8; d++) {  // channels 4d .. 4d + 3
      const V u = x[2 * d], v = x[2 * d + 1];
      const V hi = Q6_Vb_vpacko_VhVh(Q6_Vh_vadd_VhVh(v, half), Q6_Vh_vadd_VhVh(u, half)), lo = Q6_Vb_vpacke_VhVh(v, u);
      V r = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(hi, 64), hi, -1));
      r = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(r, 64), r, -1));
      V q = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(lo, 64), lo, -1));
      q = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(q, 64), q, -1));
      out[n * 8 + d] = r;
      out[16 + n * 8 + d] = q;
      sum = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(sum, r, ones), q, ones);
    }
  }
  V *bias = (V *)(A.bias + (h * FRAMES + t) * 64);
  bias[0] = Q6_V_vsplat_R(s->e << 10 | s->m);
  bias[1] = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(s->b), Q6_Vw_vasl_VwR(sum, 7));
}
// The values become weights: the 32 tokens of a frame are inputs. [head][channel tile]{10 tiles of high bytes, 10 of low bytes}, the last tile of each is empty
static void value_task(const Job *j, int w, int i) {
  const int h = i % HEADS, t = j->band + i / HEADS;
  const V sign = SIGN, top = splat(32639), half = splat(128);
  (void)w;
  for (int n = 0; n < 2; n++) {
    const V *a = A.v + (t * CT + h * 2 + n) * 16;
    V *out = A.vw + (h * 2 + n) * 160 + t * 8;
    for (int g = 0; g < 8; g++) {  // tokens 4g .. 4g + 3: bytes t0 t1 t2 t3 in the word of each channel
      const V u = Q6_Vh_vmin_VhVh(XOR(a[2 * g], sign), top), v = Q6_Vh_vmin_VhVh(XOR(a[2 * g + 1], sign), top);
      const V hi = Q6_Vb_vshuffo_VbVb(Q6_Vh_vadd_VhVh(v, half), Q6_Vh_vadd_VhVh(u, half)), lo = Q6_Vb_vshuffe_VbVb(v, u);  // t0 t2 t1 t3
#define ORDER(z)                                          \
  Q6_V_vor_VV(Q6_V_vand_VV(z, Q6_V_vsplat_R(0xff0000ff)), \
              Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vw_vasl_VwR(z, 8), Q6_V_vsplat_R(0x00ff0000)), Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(z, 8), Q6_V_vsplat_R(0x0000ff00))))
      out[g] = ORDER(hi);
      out[80 + g] = ORDER(lo);
    }
  }
}
static void extra_task(const Job *j, int w, int i) {  // low parts of the queries of one head: band = first frame
  const V sign = SIGN;
  const int t = j->band + i;
  const V *a = A.q + (t * CT + j->n * 2) * 16;
  V *out = j->z + t * 32;
  (void)w;
  for (int k = 0; k < 32; k++) out[k] = XOR(low_part(XOR(a[k], sign)), sign);
}

// ***** softmax *****
// Scores of one head and frame t: tiles 0..t of 32 queries x 32 keys. In place: weights 0..65535, and their low parts.
static __attribute__((noinline)) void softmax_frame(V *p, int t, int shift) {
  const int tiles = t + 1;
  const V none = Q6_V_vzero(), c0 = exp_table[0], c1 = exp_table[1], c2 = exp_table[2], c3 = exp_table[3], fine = splat((1 << shift) - 1), most = splat(15),
          half = splat(128);
  V top[16], sums[16], *last = p + t * 16;
  VV total[16];
  int G[32] __attribute__((aligned(128))), e[32] __attribute__((aligned(128)));
  for (int i = 0; i < 16; i++) {
    top[i] = last[i] = Q6_V_vand_VV(last[i], diagonal[i]);
    total[i] = Q6_W_vcombine_VV(none, none);
  }
  for (int n = 0; n < t; n++)
    for (int i = 0; i < 16; i++) top[i] = Q6_Vuh_vmax_VuhVuh(top[i], p[n * 16 + i]);
  for (int i = 0; i < 16; i += 2) {
    V m = top[i], q = top[i + 1];
    for (int k = 64; k >= 4; k >>= 1) {
      m = Q6_Vuh_vmax_VuhVuh(m, Q6_V_vror_VR(m, k));
      q = Q6_Vuh_vmax_VuhVuh(q, Q6_V_vror_VR(q, k));
    }
    top[i] = m;
    top[i + 1] = q;
  }  // two queries: even and odd halfwords
  // 2^-(distance from the largest score). The loops run over independent rows, because each result needs a long chain of instructions.
#define POWER(m, x, k, f) \
  const V d##k = Q6_Vh_vsub_VhVh(m, x), k = Q6_Vuh_vmin_VuhVuh(Q6_Vuh_vlsr_VuhR(d##k, shift), most), f = Q6_Vh_vasl_VhR(Q6_V_vand_VV(d##k, fine), 15 - shift)
#define STEP(e, f, c) e = Q6_Vh_vadd_VhVh(c, Q6_Vh_vmpy_VhVh_s1_rnd_sat(e, f))
  for (int n = 0; n < tiles; n++) {
    V *restrict a = p + n * 16;
    const V *restrict mask = diagonal;
    const int end = n == t;
    for (int i = 0; i < 16; i += 4) {
      POWER(top[i], a[i], k0, f0);
      POWER(top[i + 1], a[i + 1], k1, f1);
      POWER(top[i + 2], a[i + 2], k2, f2);
      POWER(top[i + 3], a[i + 3], k3, f3);
      V e0 = c3, e1 = c3, e2 = c3, e3 = c3;
      STEP(e0, f0, c2);
      STEP(e1, f1, c2);
      STEP(e2, f2, c2);
      STEP(e3, f3, c2);
      STEP(e0, f0, c1);
      STEP(e1, f1, c1);
      STEP(e2, f2, c1);
      STEP(e3, f3, c1);
      STEP(e0, f0, c0);
      STEP(e1, f1, c0);
      STEP(e2, f2, c0);
      STEP(e3, f3, c0);
      e0 = Q6_Vh_vlsr_VhVh(e0, k0);
      e1 = Q6_Vh_vlsr_VhVh(e1, k1);
      e2 = Q6_Vh_vlsr_VhVh(e2, k2);
      e3 = Q6_Vh_vlsr_VhVh(e3, k3);
      if (end) {
        e0 = Q6_V_vand_VV(e0, mask[i]);
        e1 = Q6_V_vand_VV(e1, mask[i + 1]);
        e2 = Q6_V_vand_VV(e2, mask[i + 2]);
        e3 = Q6_V_vand_VV(e3, mask[i + 3]);
      }
      a[i] = e0;
      a[i + 1] = e1;
      a[i + 2] = e2;
      a[i + 3] = e3;
      total[i] = Q6_Ww_vaddacc_WwVuhVuh(total[i], e0, none);
      total[i + 1] = Q6_Ww_vaddacc_WwVuhVuh(total[i + 1], e1, none);
      total[i + 2] = Q6_Ww_vaddacc_WwVuhVuh(total[i + 2], e2, none);
      total[i + 3] = Q6_Ww_vaddacc_WwVuhVuh(total[i + 3], e3, none);
    }
  }
  for (int i = 0; i < 16; i++) sums[i] = BOTH(total[i]);
  const V all = whole_to_float(pair_sums(sums)), y = roots(all),
          power = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(all, 23), Q6_V_vsplat_R(127));  // the sum is between 2^power and twice that
  const V k = nearest_codes(mulf(mulf(y, y), Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(power, Q6_V_vsplat_R(15 + 127)), 23)), 1.0f, 65535);
  *(V *)G = Q6_Vh_vpacke_VwVw(k, k);
  *(V *)e = power;
  for (int i = 0; i < 16; i++) {
    const int s0 = e[2 * i] - 1, s1 = e[2 * i + 1] - 1;
    const V g = Q6_V_vsplat_R(G[i]), r0 = Q6_V_vsplat_R(1 << (s0 - 1)), r1 = Q6_V_vsplat_R(1 << (s1 - 1));
    V *restrict a = p + i, *restrict low = p + tiles * 16 + i;
    for (int n = 0; n < tiles; n++, a += 16, low += 16) {
      const VV v = Q6_Wuw_vmpy_VuhVuh(*a, g);
      const V y = Q6_Vuh_vsat_VuwVuw(Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_V_hi_W(v), r1), s1), Q6_Vuw_vlsr_VuwR(Q6_Vw_vadd_VwVw(Q6_V_lo_W(v), r0), s0));
      *a = y;
      *low = Q6_Vuh_vlsr_VuhR(Q6_Vuh_vadd_VuhVuh_sat(y, half), 8);
    }
  }
}
static void softmax_task(const Job *j, int w, int i) {  // the longest rows first
  const int t = j->band - i;
  softmax_frame(j->z + 2 * TRI(t) * 16, t, j->n);
  (void)w;
}

// ***** layers *****
static void tokens_task(const Job *j, int w, int i) {
  const int t = j->band + i;
  norm_tile(j->x + t * CT * 16, j->z + t * CT * 16, CT, j->p, ((const NormParams *)j->p)->fi, 0x8000, 0, 0);
  (void)w;
}
// The old frames of the next window are already known. prepare_next() computes their keys and values in the pause after a frame, and keeps them here:
// [side][layer]
static V *known;
#define KNOWN(side, layer) (known + ((side) * 4 + (layer)) * KEEP)
static void keep_part(V *d, const V *a, int n) {  // DMA reads it behind the caches
  copy(d, a, n);
  __asm__ volatile("{ syncht }" : : : "memory");
  for (int i = 0; i < n * 4; i++) __asm__ volatile("dccleaninva(%0)" : : "r"((char *)d + i * 32) : "memory");
}
static void keep_task(const Job *j, int w, int i) {  // one head
  V *d = j->h;
  (void)w;
  keep_part(d + i * FRAMES * 32, A.kw + i * FRAMES * 32, OLD * 32);
  d += KEYS;
  keep_part(d + i * FRAMES * 2, (V *)A.bias + i * FRAMES * 2, OLD * 2);
  d += WORDS;
  for (int o = 0; o < 4; o++) keep_part(d + i * 320 + o * 80, A.vw + i * 320 + o * 80, OLD * 8);
}
static void load_set(int layer) {  // layer: side * 4 + layer
  if (layer < 8) transfer(&sets[layer % 2].d, known + layer * KEEP, sets[layer % 2].kw, KEEP * 128);
}
// 16 output tiles for each frame. Returns the group that adds the two passes.
static int token_product(const V *in, V *out, int frames) {
  Job j = {.x = out, .q = A.low, .sites = frames};
  const int joined = post(join_task, &j, CT, 1, tiles_done + 1, 1, -1);
  const Place p = {.in = (const uint8_t *)in,
                   .in_stride = CT * 2048,
                   .out = (uint8_t *)out,
                   .tile_stride = 2048,
                   .site_stride = CT * 2048,
                   .low = (uint8_t *)A.low,
                   .low_ring = LOWS,
                   .low_busy = low_busy};
  product(&p, CT, CT, frames);
  return joined;
}
// Queries of the frames q0..8 (or ..q1), keys and values of the frames k0..k1-1. keep: where to store keys and values of old frames, or 0. loaded: the transfer
// that loads them, or 0
static void attention(int q0, int q1, int k0, int k1, V *keep, Dma *loaded) {
  const int frames = q1 - q0;
  const NormParams *np = take(128 + 2 * CT * 128);
  const ScoreParams *s = take(sizeof(ScoreParams));
  Job j = {.x = A.x, .z = A.n, .p = np, .band = k0};
  finish(post(tokens_task, &j, k1 - k0, 0, 0, 0, -1));
  // queries, keys, values: 16 output tiles each
  int queries = -1, joined = -1;
  if (frames) {
    joined = token_product(A.n + q0 * CT * 16, A.q + q0 * CT * 16, frames);
    Job q = {.p = &s->q, .band = q0};
    queries = post(query_task, &q, HEADS * frames, 0, 0, 0, joined);
  }
  token_product(A.n + k0 * CT * 16, A.k + k0 * CT * 16, k1 - k0);
  joined = token_product(A.n + k0 * CT * 16, A.v + k0 * CT * 16, k1 - k0);
  finish(joined);
  if (loaded) arrive(loaded);  // it also writes the place of the newest frame
  Job k = {.p = s, .band = k0};
  int ready_kv = post(key_task, &k, HEADS * (k1 - k0), 0, 0, 0, -1);
  ready_kv = post(value_task, &k, HEADS * (k1 - k0), 0, 0, 0, ready_kv);
  if (keep) {
    Job c = {.h = keep};
    ready_kv = post(keep_task, &c, HEADS, 0, 0, 0, ready_kv);
  }
  finish(ready_kv);
  if (!frames) return;
  int soft[HEADS], ready[HEADS];
  for (int h = 0; h < 2; h++) {
    Job e = {.z = A.qe[h], .n = h, .band = q0};
    ready[h] = post(extra_task, &e, frames, 1, tiles_done, 0, queries);
  }
  for (int h = 0; h <= HEADS; h++) {
    if (h < HEADS) {  // scores
      finish(ready[h]);
      for (int t = q0; t < q1; t++)
        for (int n = 0; n <= t; n++) {
          const uint8_t *kw = (const uint8_t *)(A.kw + (h * FRAMES + n) * 32);
          hmx_start(A.bias + (h * FRAMES + n) * 64);
          hmx_add(A.q + (t * CT + h * 2) * 16, kw, 2);
          hmx_add(A.qe[h % 2] + t * 32, kw + 2048, 2);
          hmx_store(A.p[h % 2] + (2 * TRI(t) + n) * 16);
        }
      __asm__ volatile("{ syncht }");
      Job f = {.z = A.p[h % 2], .n = s->shift, .band = q1 - 1};
      soft[h] = post(softmax_task, &f, frames, 0, 0, 0, -1);
    }
    if (h) {  // weights x values, to the place of the queries
      const int g = h - 1;
      finish(soft[g]);
      for (int t = q0; t < q1; t++)
        for (int o = 0; o < 2; o++) {
          const uint8_t *vw = (const uint8_t *)(A.vw + (g * 2 + o) * 160);
          const V *pt = A.p[g % 2] + 2 * TRI(t) * 16;
          hmx_start(A.plain);
          hmx_add(pt, vw, t + 1);
          hmx_add(pt + (t + 1) * 16, vw + 10240, t + 1);
          hmx_store(A.q + (t * CT + g * 2 + o) * 16);
        }
      __asm__ volatile("{ syncht }");
      if (h + 1 < HEADS) {
        Job e = {.z = A.qe[g % 2], .n = h + 1, .band = q0};
        ready[h + 1] = post(extra_task, &e, frames, 1, tiles_done, 0, -1);
      }
    }
  }
  V *ring = A.p[0] + 2 * TRI(q0) * 16;
  V *low = A.p[1] + 2 * TRI(q0) * 16;
  Job u = {.x = A.x + q0 * CT * 16, .b = ring, .q = low, .sites = frames, .tiles = CT};
  const int sum = post(update2_task, &u, CT, 1, tiles_done + 1, 1, -1);
  const Place o = {.in = (uint8_t *)(A.q + q0 * CT * 16),
                   .in_stride = CT * 2048,
                   .out = (uint8_t *)ring,
                   .tile_stride = frames * 2048,
                   .site_stride = 2048,
                   .ring = RING_B,
                   .busy = busy,
                   .low = (uint8_t *)low,
                   .low_ring = LOWS,
                   .low_busy = low_busy};
  product(&o, CT, CT, frames);
  finish(sum);
}
// x: 16 channel tiles in each frame. n, h, b: memory for the normalized tokens, the hidden tokens and the sums
static void token_mlp(V *x, V *n, V *h, V *b, int frames) {
  const NormParams *np = take(128 + 2 * CT * 128);
  const GeluTile *p = take(2 * CT * sizeof(GeluTile));
  V *keep = gelu_lines;
  gelu_lines = keep - 2;  // the other gelu
  Job j = {.x = x, .z = n, .p = np};
  finish(post(tokens_task, &j, frames, 0, 0, 0, -1));
  V *low = b + RING_B * frames * 16;  // the second pass
  Job g = {.h = h, .p = p, .q = low, .hidden = 2 * CT, .sites = frames, .per = 2};
  const int smooth = post(gelu2_task, &g, CT, 1, tiles_done + 2, 2, -1);
  const Place one = {.in = (uint8_t *)n,
                     .in_stride = CT * 2048,
                     .out = (uint8_t *)h,
                     .tile_stride = 2048,
                     .site_stride = 2 * CT * 2048,
                     .low = (uint8_t *)low,
                     .low_ring = LOWS,
                     .low_busy = low_busy};
  product(&one, CT, 2 * CT, frames);
  Job u = {.x = x, .b = b, .q = low, .sites = frames, .tiles = CT};
  const int sum = post(update2_task, &u, CT, 1, tiles_done + 1, 1, -1);
  finish(smooth);
  const Place two = {.in = (uint8_t *)h,
                     .in_stride = 2 * CT * 2048,
                     .out = (uint8_t *)b,
                     .tile_stride = frames * 2048,
                     .site_stride = 2048,
                     .ring = RING_B,
                     .busy = busy,
                     .low = (uint8_t *)low,
                     .low_ring = LOWS,
                     .low_busy = low_busy};
  product(&two, 2 * CT, CT, frames);
  finish(sum);
  gelu_lines = keep;
}

// ***** history *****
enum { HISTORY = 129 };
static V *history[2];  // per side: the summaries of the last frames, 256 vectors each
static int now;
static V encodings[2][FRAMES][CT],
    guessed[2][FRAMES][CT];  // desire, traffic side and delays, in codes of the residual. One vector per channel tile. guessed: for the next frame
static int known_for = -1;  // the frame that the known keys and values belong to
static void store_task(const Job *j, int w, int i) {
  copy(j->z, j->x, j->n);
  (void)w;
  (void)i;
}
static void tokens_in_task(const Job *j, int w, int i) {  // frame t of the window that ends with the frame per
  const int t = j->band + i;
  const V(*const code)[FRAMES][CT] = (const V(*)[FRAMES][CT])j->b, *h = history[j->n] + (j->per + HISTORY - 4 * (FRAMES - 1 - t)) % HISTORY * 256,
                 *scale = j->p, *pos = (const V *)j->q + t * 256;
  V *x = A.x + t * 256;
  (void)w;
  for (int c = 0; c < CT; c++) {
    const V a = scale[c], e = code[j->n][t][c];
    if (!(c & 3)) {
      fetch(h + (c + 4) * 16, 8192);
      fetch(pos + (c + 4) * 16, 8192);
    }
    for (int i = 0; i < 16; i++) x[c * 16 + i] = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(h[c * 16 + i], a), pos[c * 16 + i]), e);
  }
}
// features: 16 tiles of signed codes. Leaves the newest frame in the last tiles of A.x.
static void temporal(int side, const V *features) {
  V *f = summary, *n = summary + 32 * KB;
  int id;
  Job c = {.z = f, .x = (V *)features, .n = 256};
  id = post(store_task, &c, 1, 0, 0, 0, -1);
  finish(id);
  token_mlp(f, n, n + 32 * KB, n + 96 * KB, 1);
  token_mlp(f, n, n + 32 * KB, n + 96 * KB, 1);
  Job k = {.z = history[side] + now * 256, .x = f, .n = 256};
  finish(post(store_task, &k, 1, 0, 0, 0, -1));
  const V *scale = take(CT * 128), *pos = take(FRAMES * 256 * 128);
  const int newest = known_for == now, first = newest ? OLD : 0;  // the old frames are done
  Job t = {.p = scale, .q = pos, .b = (V *)encodings, .n = side, .per = now, .band = first};
  finish(post(tokens_in_task, &t, FRAMES - first, 0, 0, 0, -1));
  if (tap_at == 208 + side * 10) return;
  for (int l = 0; l < 4; l++) {
    const int q0 = l == 3 ? OLD : first, L = side * 4 + l;
    if (newest) use_set(L % 2);
    attention(q0, FRAMES, first, FRAMES, 0, newest ? &sets[L % 2].d : 0);
    if (newest) load_set(L + 2);
    if (tap_at == 200 + side * 10 + 2 * l) return;
    token_mlp(A.x + q0 * 256, A.n + q0 * 256, A.h, A.b, FRAMES - q0);
    if (tap_at == 201 + side * 10 + 2 * l) return;
  }
}
// The old frames of the window after this one
static void prepare_side(int side) {
  take(2 * (128 + 2 * CT * 128 + 2 * CT * sizeof(GeluTile)));
  const V *scale = take(CT * 128), *pos = take(FRAMES * 256 * 128);  // not the summaries
  Job t = {.p = scale, .q = pos, .b = (V *)guessed, .n = side, .per = now + 1, .band = 0};
  finish(post(tokens_in_task, &t, OLD, 0, 0, 0, -1));
  for (int l = 0; l < 4; l++) {
    attention(0, l == 3 ? 0 : OLD, 0, OLD, KNOWN(side, l), 0);
    if (l < 3) token_mlp(A.x, A.n, A.h, A.b, OLD);
  }
}
