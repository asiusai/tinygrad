# Hexagon v68 custom kernels for Driver Monitoring (quantized 16-bit VTCM HMX + 2xHVX + float32 HMX head).
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.primitives import HVX_FLOAT_C, HMX_F32_C

DM_COMMON_C = HVX_FLOAT_C + r"""
static inline __attribute__((always_inline)) void hmx_bias(const void *bias) {
  register const void *r0 __asm__("r0") = bias;
  __asm__ volatile(".word 0x9200c3fe\n" :: "r"(r0) : "memory");
}
static inline __attribute__((always_inline)) void hmx_dot(const void *act, const void *weight, void *out, unsigned limit) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight;
  register void *r2 __asm__("r2") = out; register unsigned r3 __asm__("r3") = limit; register unsigned r4 __asm__("r4") = limit / 2;
  __asm__ volatile(".word 0x78004006, 0xa6e0c011\n"
                   ".word 0x920043e0, 0x9201e4e0\n"
                   ".word 0xa6e2e60a\n"
                   :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4) : "r6", "memory");
}

/* Fast DDR -> VTCM non-coherent user DMA (zero HVX usage on main thread, 21.6 GB/s) */
static inline void dma_start(volatile DspDmaDesc *d, const void *src, void *dst, uint32_t bytes) {
  d->next = 0;
  d->control = bytes | (1u << 29);
  d->src = (uint32_t)(uintptr_t)src;
  d->dst = (uint32_t)(uintptr_t)dst;
  __asm__ volatile("{ release(%0):st }" :: "r"(d) : "memory");
  __asm__ volatile("dmstart(%0)" :: "r"(d) : "memory");
}
static inline void dma_chain(volatile DspDmaDesc *prev, volatile DspDmaDesc *d, const void *src, void *dst, uint32_t bytes) {
  d->next = 0;
  d->control = bytes | (1u << 29);
  d->src = (uint32_t)(uintptr_t)src;
  d->dst = (uint32_t)(uintptr_t)dst;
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
static inline void dma_pw_start(volatile DspDmaDesc d[2], const void *pw_ddr, V *w_space, int in_tiles, int out_tiles, V **w_out, V **b_out) {
  const int w_vecs = EVEN(in_tiles) * out_tiles * 16;
  const int b_vecs = out_tiles * 4;
  V *aligned = (V *)(((uintptr_t)w_space + 2047u) & ~2047u);
  V *words = aligned + w_vecs;
  const uint8_t *src = (const uint8_t *)pw_ddr;
  dma_start(&d[0], src, words, (uint32_t)(b_vecs * 128));
  dma_chain(&d[0], &d[1], src + b_vecs * 128, aligned, (uint32_t)(w_vecs * 128));
  *w_out = aligned; *b_out = words;
}

/* Pipelined 2-pass HMX pointwise with 2xHVX worker join_passes (zero HVX on main thread) */
enum { LOW_SLOTS = 8 };
static volatile int g_low_busy[LOW_SLOTS] __attribute__((aligned(64)));

static void join_passes_worker(const DspJob *j, int worker, int idx) {
  (void)worker;
  const int tiles = j->sites, out_tiles = j->tiles;
  const int n = idx / tiles, t = idx % tiles;
  const int slot = idx % LOW_SLOTS;
  V *y = (V *)j->z + (t * out_tiles + n) * 16;
  const V *low = (const V *)j->h + slot * 16;
  const V *skip = j->x ? ((const V *)j->x + (t * out_tiles + n) * 16) : 0;
  const V sign = SIGN;
  if (skip) {
    for (int i = 0; i < 16; i++)
      y[i] = Q6_V_vxor_VV(Q6_Vh_vadd_VhVh_sat(Q6_V_vxor_VV(Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]), sign), Q6_V_vxor_VV(skip[i], sign)), sign);
  } else {
    for (int i = 0; i < 16; i++) y[i] = Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]);
  }
  dsp_store_release(&g_low_busy[slot], 0);
}

__attribute__((target("no-hvx")))
static void pointwise_2hvx(DspCtx *ctx, const V *act, const uint8_t *w_vtcm, const uint32_t *bias_vtcm,
                           const V *skip, V *out, V *low_buf, int tiles, int in_tiles, int out_tiles) {
  const unsigned limit = (unsigned)in_tiles * 2048u - 1u, plane = (unsigned)EVEN(in_tiles) * 1024u;
  const int total = out_tiles * tiles;
  for (int i = 0; i < LOW_SLOTS; i++) g_low_busy[i] = 0;
  int base = dsp_load_acquire(ctx->tiles_done);
  DspJob j = {0};
  j.z = out; j.h = low_buf; j.x = (void *)skip; j.sites = tiles; j.tiles = out_tiles;
  int gid = ctx->post(join_passes_worker, &j, total, 1, base + 1, 1, -1);

  int count = 0;
  for (int n = 0; n < out_tiles; n++) {
    const uint8_t *w = w_vtcm + (unsigned)n * plane * 2u;
    for (int t = 0; t < tiles; t++, count++) {
      int slot = count % LOW_SLOTS;
      while (dsp_load_acquire(&g_low_busy[slot]) && !dsp_load_acquire(ctx->dead)) ctx->pause();
      const V *a = act + t * in_tiles * 16;
      V *y = out + (t * out_tiles + n) * 16;
      V *l = low_buf + slot * 16;
      hmx_bias(bias_vtcm + n * 128);
      hmx_dot(a, w, y, limit);
      hmx_bias(bias_vtcm + n * 128 + 64);
      hmx_dot(a, w + plane, l, limit);
      __asm__ volatile("{ syncht }" ::: "memory");
      dsp_store_release(&g_low_busy[slot], 1);
      dsp_add_release(ctx->tiles_done, 1);
    }
  }
  ctx->finish(gid);
}

__attribute__((target("no-hvx")))
static void pw_layer_2hvx(DspCtx *ctx, const V *in, const V *skip, V *out, const void *pw_ddr,
                          V *w_space, V *low_buf, int tiles, int in_tiles, int out_tiles) {
  DspDmaDesc d[2] __attribute__((aligned(64)));
  V *aligned, *words;
  dma_pw_start(d, pw_ddr, w_space, in_tiles, out_tiles, &aligned, &words);
  dma_wait(&d[1]);
  pointwise_2hvx(ctx, in, (const uint8_t *)aligned, (const uint32_t *)words, skip, out, low_buf, tiles, in_tiles, out_tiles);
}

/* 16-bit quantized GeLU LUT64 */
typedef struct { V limit, shift, gain, size, zero; } GeluChannels;
static inline VV lut64(V index, V table) {
  VV r = Q6_Wh_vlut16_VbVhR(index, table, 0);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 1);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 2);
  return Q6_Wh_vlut16or_WhVbVhR(r, index, table, 3);
}
static __attribute__((noinline)) void gelu_range(const V *src, V *dst, const V table[3], const GeluChannels *channels,
                                                 int tiles, int channel_tiles, int first, int last) {
  const V sign = SIGN, low = Q6_Vh_vsplat_R(511), none = Q6_V_vzero(), c0 = table[0], c1 = table[1], c2 = table[2];
  for (int c = first; c < last; c++) {
    const V limit = channels[c].limit, shift = channels[c].shift, gain = channels[c].gain, size = channels[c].size, zero = channels[c].zero;
    for (int t = 0; t < tiles; t++) {
      const V *s = src + (t * channel_tiles + c) * 16;
      V *d = dst + (t * channel_tiles + c) * 16;
      for (int i = 0; i < 16; i += 2) {
        V a = Q6_V_vxor_VV(s[i], sign), b = Q6_V_vxor_VV(s[i + 1], sign);
        V ua = Q6_Vh_vasl_VhVh(Q6_Vh_vmin_VhVh(Q6_Vh_vabs_Vh_sat(a), limit), shift);
        ua = Q6_Vh_vadd_VhVh(ua, Q6_Vh_vmpy_VhVh_s1_rnd_sat(ua, gain));
        V ub = Q6_Vh_vasl_VhVh(Q6_Vh_vmin_VhVh(Q6_Vh_vabs_Vh_sat(b), limit), shift);
        ub = Q6_Vh_vadd_VhVh(ub, Q6_Vh_vmpy_VhVh_s1_rnd_sat(ub, gain));
        V index = Q6_Vb_vshuffe_VbVb(Q6_Vuh_vlsr_VuhR(ub, 9), Q6_Vuh_vlsr_VuhR(ua, 9));
        V fa = Q6_Vh_vasl_VhR(Q6_V_vand_VV(ua, low), 6), fb = Q6_Vh_vasl_VhR(Q6_V_vand_VV(ub, low), 6);
        VV k0 = lut64(index, c0), k1 = lut64(index, c1), k2 = lut64(index, c2);
        V ha = Q6_Vh_vadd_VhVh(Q6_V_lo_W(k1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(k2), fa));
        V hb = Q6_Vh_vadd_VhVh(Q6_V_hi_W(k1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(k2), fb));
        ha = Q6_Vh_vadd_VhVh(Q6_V_lo_W(k0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(ha, fa));
        hb = Q6_Vh_vadd_VhVh(Q6_V_hi_W(k0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(hb, fb));
        V pa = Q6_Vh_vasl_VhR(Q6_Vh_vmax_VhVh(a, none), 1), pb = Q6_Vh_vasl_VhR(Q6_Vh_vmax_VhVh(b, none), 1);
        d[i] = Q6_Vuh_vadd_VuhVuh_sat(pa, Q6_Vh_vsub_VhVh(zero, Q6_Vh_vmpy_VhVh_s1_rnd_sat(ha, size)));
        d[i + 1] = Q6_Vuh_vadd_VuhVuh_sat(pb, Q6_Vh_vsub_VhVh(zero, Q6_Vh_vmpy_VhVh_s1_rnd_sat(hb, size)));
      }
    }
  }
}

static void gelu_sites_worker(const DspJob *j, int worker, int i) {
  (void)worker;
  const int n = j->sites, from = n * i / 8, to = n * (i + 1) / 8;
  V *x = (V *)j->z;
  gelu_range(x + from * j->tiles * 16, x + from * j->tiles * 16, (const V *)j->q, (const GeluChannels *)j->p, to - from, j->tiles, 0, j->tiles);
}
static void gelu_ch_worker(const DspJob *j, int worker, int c) {
  (void)worker;
  V *x = (V *)j->z;
  gelu_range(x, x, (const V *)j->q, (const GeluChannels *)j->p, j->sites, j->tiles, c, c + 1);
}
__attribute__((target("no-hvx")))
static int activate_post_2hvx(DspCtx *ctx, V *x, const void *ch_ddr, V *ch_vtcm, const void *tbl_ddr, V *tbl_vtcm,
                              int tiles, int channel_tiles, int by_sites) {
  DspDmaDesc d[2] __attribute__((aligned(64)));
  dma_start(&d[0], tbl_ddr, tbl_vtcm, 3 * 128);
  dma_chain(&d[0], &d[1], ch_ddr, ch_vtcm, (uint32_t)(channel_tiles * 5 * 128));
  dma_wait(&d[1]);
  DspJob j = {0};
  j.z = x; j.p = ch_vtcm; j.q = tbl_vtcm; j.sites = tiles; j.tiles = channel_tiles;
  return ctx->post(by_sites ? gelu_sites_worker : gelu_ch_worker, &j, by_sites ? 8 : channel_tiles, 0, 0, 0, -1);
}
__attribute__((target("no-hvx")))
static void activate_2hvx(DspCtx *ctx, V *x, const void *ch_ddr, V *ch_vtcm, const void *tbl_ddr, V *tbl_vtcm,
                          int tiles, int channel_tiles, int by_sites) {
  ctx->finish(activate_post_2hvx(ctx, x, ch_ddr, ch_vtcm, tbl_ddr, tbl_vtcm, tiles, channel_tiles, by_sites));
}

/* Depthwise 3x3 / 5x5 (stride 1 or 2) on 2xHVX workers */
typedef struct { V bias, shift, pad; } DepthwiseChannels;
typedef struct { const V *src; const V *pads; int height, columns, tiles, c; } DwInputs;

static inline __attribute__((always_inline)) void dw_input_pairs(DwInputs in, V *pairs, int iy, int x, int n, int stride, int before, int count, int fast) {
  const int first = stride * x, middle = stride * n, row = iy * in.columns, inside = (unsigned)iy < (unsigned)in.height;
  const V sign = SIGN;
  if (fast) {
    const int q = row + first, edge = q & 15, base = ((q >> 4) * in.tiles + in.c) * 16 + edge;
    const int ib = edge ? base - before : base + 16 - before - 16 * in.tiles;
    const int ia = edge + middle < 16 ? base + middle : base + 16 * in.tiles - edge;
    const V *low = (inside & (first != 0)) ? in.src + ib : in.pads;
    const V *at = inside ? in.src + base : in.pads;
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

static inline __attribute__((always_inline)) void dw_sites(DwInputs inputs, const V *weights, V *dst, int y, int x, int n, int taps, int stride, int fast,
                                                           int at, int outputs, int o, V bias, V shift) {
  const int pairs = (taps + 1) / 2, odd = stride == 2 ? 1 : (taps / 2 + 1) / 2 - taps / 4;
  const V sign = SIGN;
  V e[4], d[4];
  _Pragma("clang loop unroll(full)") for (int j = 0; j < n; j++) e[j] = d[j] = bias;
  _Pragma("clang loop unroll(disable)") for (int r = 0; r < taps; r++) {
    const V *w = weights + r * pairs * 2;
    V in[2 * 4 + 4];
    dw_input_pairs(inputs, in, stride * y + r - taps / 2, x, n, stride, stride == 2 ? pairs / 2 : (taps / 2 + 1) / 2, stride * (n - 1) + pairs + odd, fast);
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

static inline __attribute__((always_inline)) void dw_rows(DwInputs inputs, const V *weights, V *dst, int y0, int y1, int out_columns, int taps, int stride,
                                                          int fast, int outputs, int o, V bias, V shift) {
  for (int y = y0; y < y1; y++) {
    int x = 0;
    _Pragma("clang loop unroll(disable)") for (; x + 4 <= out_columns; x += 4)
      dw_sites(inputs, weights, dst, y, x, 4, taps, stride, fast, y * out_columns + x, outputs, o, bias, shift);
    if (!fast) for (; x < out_columns; x++) dw_sites(inputs, weights, dst, y, x, 1, taps, stride, 0, y * out_columns + x, outputs, o, bias, shift);
  }
}

static inline __attribute__((always_inline)) void dw_part_impl(const DspJob *j, int worker, int i, int taps, int stride) {
  const int o = i / 2, pairs = (taps + 1) / 2, outputs = j->tiles, columns = j->width / 2;
  const int out_height = stride == 2 ? (j->height + 1) / 2 : j->height;
  const int out_columns = stride == 2 ? columns / 2 : columns;
  const int y0 = i % 2 ? (out_height + 1) / 2 : 0, y1 = i % 2 ? out_height : (out_height + 1) / 2;
  const DepthwiseChannels *ch = (const DepthwiseChannels *)j->p + o;
  V *pads = (V *)j->b + 128 * worker;
  for (int k = 0; k < 8; k++) pads[k] = Q6_V_vxor_VV(ch->pad, SIGN);
  const DwInputs inputs = {(const V *)j->x, pads, j->height, columns, outputs, o};
  const V *w = (const V *)j->q + o * taps * pairs * 2;
  if (columns % (4 * stride) == 0) dw_rows(inputs, w, (V *)j->z, y0, y1, out_columns, taps, stride, 1, outputs, o, ch->bias, ch->shift);
  else dw_rows(inputs, w, (V *)j->z, y0, y1, out_columns, taps, stride, 0, outputs, o, ch->bias, ch->shift);
}

static void dw_border_worker(const DspJob *j, int worker, int c) {
  (void)worker;
  const int height = j->height, width = j->n, padded = j->width, taps = j->per, channel_tiles = j->tiles;
  if (width == padded) return;
  const V even = Q6_V_vsplat_R(0xffff), odd = Q6_V_vsplat_R(0xffff0000), sign = SIGN;
  const V zero = Q6_V_vxor_VV(((const DepthwiseChannels *)j->p)[c].pad, sign);
  V *x = (V *)j->x;
  for (int y = 0; y < height; y++)
    for (int s = width / 2; s <= (width - 1 + taps / 2) / 2 && s < padded / 2; s++) {
      const int at = y * padded / 2 + s;
      V *v = x + (at / 16 * channel_tiles + c) * 16 + at % 16;
      *v = (s == width / 2 && (width & 1)) ? Q6_V_vor_VV(Q6_V_vand_VV(*v, even), Q6_V_vand_VV(zero, odd)) : zero;
    }
}

static void dw3_s1(const DspJob *j, int w, int i) { dw_part_impl(j, w, i, 3, 1); }
static void dw5_s1(const DspJob *j, int w, int i) { dw_part_impl(j, w, i, 5, 1); }
static void dw3_s2(const DspJob *j, int w, int i) { dw_part_impl(j, w, i, 3, 2); }
static void dw5_s2(const DspJob *j, int w, int i) { dw_part_impl(j, w, i, 5, 2); }

__attribute__((target("no-hvx")))
static int filter_post_2hvx(DspCtx *ctx, V *in, V *out, const void *dw_ddr, V *w_vtcm, V *pad_scratch,
                            int height, int width, int padded, int channel_tiles, int taps, int stride) {
  const int ch_vecs = channel_tiles * 3;
  const int w_vecs = channel_tiles * taps * (taps + 1);
  dma_to_vtcm(dw_ddr, w_vtcm, (uint32_t)((ch_vecs + w_vecs) * 128));
  DspJob j = {0};
  j.x = in; j.z = out; j.b = pad_scratch; j.p = w_vtcm; j.q = w_vtcm + ch_vecs;
  j.height = height; j.width = padded; j.n = width; j.tiles = channel_tiles; j.per = taps;
  int after = -1;
  if (width != padded) after = ctx->post(dw_border_worker, &j, channel_tiles, 0, 0, 0, -1);
  DspWorkFn fn = (stride == 2) ? (taps == 5 ? dw5_s2 : dw3_s2) : (taps == 5 ? dw5_s1 : dw3_s1);
  return ctx->post(fn, &j, 2 * channel_tiles, 0, 0, 0, after);
}
__attribute__((target("no-hvx")))
static void filter_channels_2hvx(DspCtx *ctx, V *in, V *out, const void *dw_ddr, V *w_vtcm, V *pad_scratch,
                                 int height, int width, int padded, int channel_tiles, int taps, int stride) {
  ctx->finish(filter_post_2hvx(ctx, in, out, dw_ddr, w_vtcm, pad_scratch, height, width, padded, channel_tiles, taps, stride));
}
"""

DM_STEM_C = DM_COMMON_C + r"""
enum { DM_ROWS = 120, DM_LINE = 12, DM_RING = 32 };
typedef struct { uint8_t columns[DM_LINE][128]; int base[DM_LINE], rows[960], stop, stride; float calibration[3]; } DmCamera;

static struct {
  const DmCamera *camera;
  const uint8_t *image;
  V *lines, *slot[2], *out, *low_buf;
  volatile int *dead;
  volatile int scaled, used, next_part, hmx_ready, next_join;
  volatile int done_parts[DM_ROWS];
} g_patch;
static inline V *dm_line_of(int row) { return g_patch.lines + (row & (DM_RING - 1)) * (DM_LINE + 1) + 1; }

static __attribute__((noinline)) void dm_scale_line(int row) {
  const DmCamera *c = g_patch.camera;
  V *out = dm_line_of(row);
  if (c->rows[row] < 0) { for (int i = 0; i < DM_LINE; i++) out[i] = Q6_Vb_vsplat_R(16); return; }
  const uint8_t *in = g_patch.image + c->rows[row] * c->stride;
  for (int i = 0; i < DM_LINE; i++) {
    const V index = ((const V *)c->columns)[i];
    const V t = Q6_Vb_vshuff_Vb(*(const HVX_UVector *)(in + c->base[i]));
    V x = Q6_Vb_vlut32_VbVbR(index, t, 0);
    x = Q6_Vb_vlut32or_VbVbVbR(x, index, t, 1);
    x = Q6_Vb_vlut32or_VbVbVbR(x, index, t, 2);
    out[i] = Q6_Vb_vlut32or_VbVbVbR(x, index, t, 3);
  }
}

static __attribute__((noinline)) void dm_scale_row_inline(int y) {
  const DmCamera *c = g_patch.camera;
  if (y + 1 < DM_ROWS) {
    const int *next = c->rows + 8 * y + 8; int last = 7;
    while (last && next[last] < 0) last--;
    if (next[0] >= 0) Q6_l2fetch_AP((void *)(g_patch.image + next[0] * c->stride),
                                    ((uint64_t)c->stride << 32) | ((unsigned)c->stride << 16) | (next[last] - next[0] + 1));
  }
  for (int i = 0; i < 8; i++) dm_scale_line(8 * y + i);
  __asm__ volatile("{ syncht }" ::: "memory");
  dsp_store_release(&g_patch.scaled, y + 1);
}

static __attribute__((noinline)) void dm_patch_part(int y, int i, V *out) {
  const V none = Q6_V_vzero();
  const int first = 8 * y - 4 + (i % 3) * 4;
  for (int v = 0; v < DM_LINE; v++) {
    V x[4];
    for (int r = 0; r < 4; r++) {
      if (first + r < 0) { x[r] = none; continue; }
      const V *l = dm_line_of(first + r) + v;
      x[r] = i < 3 ? Q6_V_vlalign_VVR(l[0], l[-1], 4) : Q6_V_valign_VVR(v + 1 < DM_LINE ? l[1] : none, l[0], 4);
    }
    VV a = Q6_W_vshuff_VVR(x[1], x[0], 15), b = Q6_W_vshuff_VVR(x[3], x[2], 15);
    a = Q6_W_vshuff_VVR(Q6_V_hi_W(a), Q6_V_lo_W(a), 1); b = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_lo_W(b), 1);
    a = Q6_W_vshuff_VVR(Q6_V_hi_W(a), Q6_V_lo_W(a), -16); b = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_lo_W(b), -16);
    const VV c = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -32), d = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -32);
    const V u[4] = {Q6_V_lo_W(c), Q6_V_hi_W(c), Q6_V_lo_W(d), Q6_V_hi_W(d)};
    V *o = out + (v / 2 * 6 + i) * 16 + (v % 2) * 8;
    for (int p = 0; p < 4; p++) { VV w = Q6_W_vshuff_VVR(u[p], none, -1); o[2 * p] = Q6_V_lo_W(w); o[2 * p + 1] = Q6_V_hi_W(w); }
  }
}

static inline int dm_try_join(void) {
  int j = dsp_load_acquire(&g_patch.next_join);
  while (j < dsp_load_acquire(&g_patch.hmx_ready)) {
    if (__atomic_compare_exchange_n(&g_patch.next_join, &j, j + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      const int slot = j % LOW_SLOTS;
      V *y = g_patch.out + j * 16;
      const V *low = g_patch.low_buf + slot * 16;
      for (int i = 0; i < 16; i++) y[i] = Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]);
      __asm__ volatile("{ syncht }" ::: "memory");
      dsp_store_release(&g_low_busy[slot], 0);
      return 1;
    }
  }
  return 0;
}

static inline int dm_try_part(void) {
  int k = dsp_load_acquire(&g_patch.next_part);
  while (k < DM_ROWS * 6) {
    const int row = k / 6;
    if (row >= dsp_load_acquire(&g_patch.scaled) || row >= dsp_load_acquire(&g_patch.used) + 2) return 0;
    if (__atomic_compare_exchange_n(&g_patch.next_part, &k, k + 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      dm_patch_part(row, k % 6, g_patch.slot[row & 1]);
      __asm__ volatile("{ syncht }" ::: "memory");
      dsp_add_release(&g_patch.done_parts[row], 1);
      return 1;
    }
  }
  return 0;
}

static void dm_zero_lines_worker(const DspJob *j, int worker, int i) {
  (void)j; (void)worker;
  g_patch.lines[i * (DM_LINE + 1)] = Q6_V_vzero();
}

/* Persistent 2-worker stem pipeline: worker 0 scales rows + helps patch/join; worker 1 joins + patches */
static void dm_stem_workers(const DspJob *j, int worker, int role) {
  (void)j; (void)worker;
  if (role == 0) {
    for (int sy = 0; sy < DM_ROWS; sy++) {
      while (sy >= dsp_load_acquire(&g_patch.used) + 3 && !dsp_load_acquire(g_patch.dead)) {
        if (!dm_try_join() && !dm_try_part()) __asm__ volatile("{ pause(#8) }");
      }
      if (dsp_load_acquire(g_patch.dead)) return;
      dm_scale_row_inline(sy);
    }
  }
  while ((dsp_load_acquire(&g_patch.next_join) < DM_ROWS * 6 || dsp_load_acquire(&g_patch.next_part) < DM_ROWS * 6) && !dsp_load_acquire(g_patch.dead)) {
    if (!dm_try_join() && !dm_try_part()) __asm__ volatile("{ pause(#8) }");
  }
}
"""

DM_FILTER3_C = DM_COMMON_C + r"""
static struct { const V *in; V *columns; V pad; int y, rows, width; } g_f3;
static void dm_f3_part_worker(const DspJob *j, int worker, int part) {
  (void)j; (void)worker;
  const int columns = g_f3.width / 2, dy = part / 3, dx = part % 3;
  const V pad = g_f3.pad;
  for (int r = 0, at = 0; r < g_f3.rows; r++) {
    const int row = 2 * (g_f3.y + r) + dy - 1, first = row * columns;
    for (int p = 0; p < columns / 2; p++, at++) {
      const int q = first + 2 * p - (dx == 0);
      const V a = row < 0 || (dx == 0 && p == 0) ? pad : g_f3.in[q];
      const V b = row < 0 ? pad : g_f3.in[q + 1];
      g_f3.columns[(at / 16 * 9 + part) * 16 + (at & 15)] = dx == 1 ? Q6_Vh_vshuffe_VhVh(b, a) : Q6_Vh_vshuffo_VhVh(b, a);
    }
  }
}
"""

DM_HEAD_STREAM_C = HMX_F32_C + r"""
/* Continuous 3 x 512 KiB VTCM DMA weight stream for float32 head linear layers */
enum { DM_SLOT = 512 << 10, DM_SLOTS = 3 };
typedef struct {
  const uint8_t *base;
  const uint32_t *sizes;
  int count, queued, used, offset;
  uint8_t *vtcm;
  DspDmaDesc d[DM_SLOTS + 1] __attribute__((aligned(64)));
  DspDmaDesc *tail;
} DmWeightStream;

static inline void dm_ws_queue(DmWeightStream *s) {
  if (s->queued == s->count) return;
  const int i = s->queued++;
  volatile DspDmaDesc *d = &s->d[i % (DM_SLOTS + 1)];
  d->next = 0;
  d->control = s->sizes[i] | (1u << 29);
  d->src = (uint32_t)(uintptr_t)(s->base + s->offset);
  d->dst = (uint32_t)(uintptr_t)(s->vtcm + (i % DM_SLOTS) * DM_SLOT);
  s->offset += s->sizes[i];
  __asm__ volatile("{ release(%0):st }" :: "r"(d) : "memory");
  if (i == 0) __asm__ volatile("dmstart(%0)" :: "r"(d) : "memory");
  else __asm__ volatile("dmlink(%0,%1)" :: "r"(s->tail), "r"(d) : "memory");
  s->tail = (DspDmaDesc *)d;
}

static inline uint8_t *dm_ws_wait(DmWeightStream *s) {
  volatile DspDmaDesc *d = &s->d[s->used % (DM_SLOTS + 1)];
  unsigned st;
  while (!(d->control >> 31)) __asm__ volatile("%0=dmpoll" : "=r"(st) :: "memory");
  return s->vtcm + (s->used % DM_SLOTS) * DM_SLOT;
}

static void dm_matrix_stream(DspCtx *ctx, DmWeightStream *s, const float *in, float *out, int rows, int inputs, int outputs, int planes) {
  V *const engine = (V *)(ctx->vtcm + (12288 + 1024) * 128);
  const int kt = inputs / 32, nt = outputs / 32, per_chunk = DM_SLOT / (kt * 1024 * planes + 1024);
  const V sign = SIGN, magic = F(MAGIC);
  V step[34];
  for (int r = 0; r < rows; r += 2) {
    const V *a = (const V *)(in + r * inputs), *b = (const V *)(in + (r + 1) * inputs);
    const V pa = Q6_Vw_vmax_VwVw(peak_vec(a, kt), F(1e-12f));
    const V pb = r + 1 < rows ? Q6_Vw_vmax_VwVw(peak_vec(b, kt), F(1e-12f)) : F(1e-12f);
    step[r] = mulf(pa, F(1.0f / 32767.0f)); step[r + 1] = mulf(pb, F(1.0f / 32767.0f));
    const V ia = mulf(reciprocal_vec(pa), F(32767.0f)), ib = mulf(reciprocal_vec(pb), F(32767.0f));
    for (int k = 0; k < kt; k++) {
      V x = maddf(a[k], ia, magic), y = r + 1 < rows ? maddf(b[k], ib, magic) : magic;
      engine[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(y, x), sign);
    }
  }
  uint8_t *const tiles = (uint8_t *)(engine + 640);
  const V high = Q6_V_vsplat_R(0xffff), half = Q6_V_vsplat_R(32768);
  for (int first = 0; first < nt; first += per_chunk) {
    const int count = nt - first < per_chunk ? nt - first : per_chunk;
    const uint8_t *w = dm_ws_wait(s), *words = w + count * kt * 1024 * planes;
    for (int n = 0; n <= count; n++) {
      if (n < count) {
        uint8_t *set = tiles + (n & 1) * 6144;
        if (planes == 2) hmx_sums16(engine, w + n * kt * 2048, set, words + n * 1024, kt * 2048 - 1, kt * 1024);
        else hmx_sums8(engine, w + n * kt * 1024, set, words + n * 1024, kt * 2048 - 1);
      }
      if (!n) continue;
      const uint8_t *t = words + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;
      const V scale = ((const V *)t)[6], bias = ((const V *)t)[7];
      for (int r = 0; r < rows; r++) {
        const V C = ((volatile V *)set)[r / 2], N = ((volatile V *)set)[16 + r / 2], L = ((volatile V *)set)[32 + r / 2];
        V c = r & 1 ? Q6_Vuw_vlsr_VuwR(C, 16) : Q6_V_vand_VV(C, high);
        V f = r & 1 ? Q6_Vuw_vlsr_VuwR(N, 16) : Q6_V_vand_VV(N, high);
        V l = r & 1 ? Q6_Vuw_vlsr_VuwR(L, 16) : Q6_V_vand_VV(L, high);
        V k = Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(c, 9), Q6_V_vsplat_R(1 << 24)), f);
        V th = Q6_Vw_vadd_VwVw(f, Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(k, half), 16), 16));
        V tl = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(l, 5), Q6_V_vsplat_R((1 << 20) - 16 - 128));
        V sum = planes == 2 ? maddf(to_float(th), F(256.0f), to_float(tl)) : maddf(to_float(th), F(256.0f), F(128.0f));
        ((V *)(out + r * outputs))[first + n - 1] = maddf(mulf(sum, scale), step[r], bias);
      }
    }
    s->used++;
    dm_ws_queue(s);
  }
}
"""

# ***** Tinygrad Custom Kernel Wrappers (arena-backed: 1 weights Tensor for minimal HCQ externs) *****

def dm_camera_stem(cam:Tensor, pixels:Tensor, arena:Tensor, a0_pw_off:int, a0_gelu_off:int, tbl_off:int) -> Tensor:
  """DM stem: nearest-neighbor camera scaler + 12x12 patchify + HMX 6->1 + GeLU (output at VTCM[0..11519])."""
  tok = Tensor.empty(16, dtype=dtypes.uint8, device=cam.device)
  fxn = dsp_kernel(
    "dm_camera_stem",
    toplevel=DM_STEM_C,
    multi_hvx=True,
    body=f"""
    V *m = (V *)dsp_ctx->vtcm;
    V *out = m, *space = m + 11520;
    const uint8_t *ar = (const uint8_t *)$3;
    const uint8_t *pw_ddr = ar + {a0_pw_off};
    V *wv = (V *)(((uintptr_t)space + 2047u) & ~2047u);
    V *low_buf = wv + 6 * 16;
    g_patch.slot[0] = low_buf + LOW_SLOTS * 16;
    g_patch.slot[1] = g_patch.slot[0] + 6 * 6 * 16;
    V *bv = g_patch.slot[1] + 6 * 6 * 16;
    g_patch.lines = bv + 4;
    dma_to_vtcm(pw_ddr, bv, 4 * 128);
    dma_to_vtcm(pw_ddr + 4 * 128, wv, 6 * 16 * 128);
    g_patch.camera = (const DmCamera *)$1;
    g_patch.image = (const uint8_t *)$2;
    g_patch.out = out;
    g_patch.low_buf = low_buf;
    g_patch.dead = dsp_ctx->dead;
    g_patch.scaled = g_patch.used = g_patch.next_part = g_patch.hmx_ready = g_patch.next_join = 0;
    for (int i = 0; i < DM_ROWS; i++) g_patch.done_parts[i] = 0;
    for (int i = 0; i < LOW_SLOTS; i++) g_low_busy[i] = 0;
    DspJob zj = {{0}};
    dsp_ctx->finish(dsp_ctx->post(dm_zero_lines_worker, &zj, DM_RING, 0, 0, 0, -1));
    int stem_gid = dsp_ctx->post(dm_stem_workers, &zj, 2, 0, 0, 0, -1);

    for (int y = 0; y < DM_ROWS; y++) {{
      while (dsp_load_acquire(&g_patch.done_parts[y]) < 6 && !dsp_load_acquire(dsp_ctx->dead)) dsp_ctx->pause();
      const V *act = g_patch.slot[y & 1];
      for (int t = 0; t < 6; t++) {{
        const int idx = y * 6 + t, slot = idx % LOW_SLOTS;
        while (dsp_load_acquire(&g_low_busy[slot]) && !dsp_load_acquire(dsp_ctx->dead)) dsp_ctx->pause();
        hmx_bias((const uint32_t *)bv);
        hmx_dot(act + t * 6 * 16, (const uint8_t *)wv, out + idx * 16, 6 * 2048 - 1);
        hmx_bias((const uint32_t *)bv + 64);
        hmx_dot(act + t * 6 * 16, (const uint8_t *)wv + 6 * 1024, low_buf + slot * 16, 6 * 2048 - 1);
        __asm__ volatile("{{ syncht }}" ::: "memory");
        dsp_store_release(&g_low_busy[slot], 1);
        dsp_store_release(&g_patch.hmx_ready, idx + 1);
      }}
      dsp_store_release(&g_patch.used, y + 1);
    }}
    dsp_ctx->finish(stem_gid);
    activate_2hvx(dsp_ctx, out, ar + {a0_gelu_off}, space + 4, ar + {tbl_off}, space, 720, 1, 1);
""",
  )
  return Tensor.custom_kernel(tok, cam, pixels, arena, fxn=fxn)[0]

def dm_conv3x3_s2_gelu(tok:Tensor, arena:Tensor, pad_off:int, pw_off:int, gelu_off:int, tbl_off:int,
                       in_off:int, out_off:int, space_off:int, height:int, width:int, out_tiles:int, rows:int) -> Tensor:
  """DM strided 3x3 conv (32ch -> out_tiles*32ch) + GeLU in VTCM."""
  tiles = rows * width // 2 // 32
  out_tiles_total = (height // 2) * (width // 2) // 32
  fxn = dsp_kernel(
    f"dm_conv3x3_s2_{height}x{width}_o{out_tiles}",
    toplevel=DM_FILTER3_C,
    multi_hvx=True,
    body=f"""
    V *m = (V *)dsp_ctx->vtcm;
    const uint8_t *ar = (const uint8_t *)$1;
    const V *in = m + {in_off}; V *out = m + {out_off}; V *space = m + {space_off};
    dma_to_vtcm(ar + {pad_off}, &g_f3.pad, 128);
    const uint8_t *pw_ddr = ar + {pw_off};
    V *wv = (V *)(((uintptr_t)space + 2047u) & ~2047u);
    V *low_buf = wv + 10 * {out_tiles} * 16;
    g_f3.columns = low_buf + LOW_SLOTS * 16;
    V *bv = g_f3.columns + {tiles} * 9 * 16;
    dma_to_vtcm(pw_ddr, bv, {out_tiles} * 4 * 128);
    dma_to_vtcm(pw_ddr + {out_tiles} * 4 * 128, wv, 10 * {out_tiles} * 16 * 128);
    g_f3.in = in; g_f3.width = {width}; g_f3.rows = {rows};
    for (int y = 0; y < {height // 2}; y += {rows}) {{
      g_f3.y = y;
      DspJob fj = {{0}};
      dsp_ctx->finish(dsp_ctx->post(dm_f3_part_worker, &fj, 9, 0, 0, 0, -1));
      pointwise_2hvx(dsp_ctx, g_f3.columns, (const uint8_t *)wv, (const uint32_t *)bv, 0,
                     out + (y / {rows}) * {tiles} * {out_tiles} * 16, low_buf, {tiles}, 9, {out_tiles});
    }}
    activate_2hvx(dsp_ctx, out, ar + {gelu_off}, space + 4, ar + {tbl_off}, space, {out_tiles_total}, {out_tiles}, 1);
""",
  )
  return Tensor.custom_kernel(tok, arena, fxn=fxn)[0]

def dm_pw_gelu(tok:Tensor, arena:Tensor, pw_off:int, gelu_off:int, tbl_off:int,
               in_off:int, out_off:int, low_off:int, w_off:int, tiles:int, in_tiles:int, out_tiles:int, by_sites:int=1) -> Tensor:
  """DM 1x1 pointwise + GeLU in VTCM."""
  fxn = dsp_kernel(
    f"dm_pw_gelu_{tiles}_{in_tiles}to{out_tiles}",
    toplevel=DM_COMMON_C,
    multi_hvx=True,
    body=f"""
    V *m = (V *)dsp_ctx->vtcm;
    const uint8_t *ar = (const uint8_t *)$1;
    pw_layer_2hvx(dsp_ctx, m + {in_off}, 0, m + {out_off}, ar + {pw_off}, m + {w_off}, m + {low_off}, {tiles}, {in_tiles}, {out_tiles});
    activate_2hvx(dsp_ctx, m + {out_off}, ar + {gelu_off}, m + {w_off} + 4, ar + {tbl_off}, m + {w_off}, {tiles}, {out_tiles}, {by_sites});
""",
  )
  return Tensor.custom_kernel(tok, arena, fxn=fxn)[0]

def dm_inverted_block(tok:Tensor, arena:Tensor, start_off:int, exp_off:int, exp_gelu_off:int, mid_off:int, mid_gelu_off:int, out_off_w:int,
                      tbl_off:int, x_off:int, next_off:int, height:int, width:int, padded:int,
                      in_ch:int, start_k:int, wide_ch:int, mid_k:int, stride:int, out_ch:int, residual:bool) -> Tensor:
  """Reusable Driver Monitoring inverted-bottleneck block (optional start DW -> expand PW+GeLU -> optional mid DW+GeLU -> proj PW + optional skip)."""
  tiles0 = (height * padded + 31) // 32
  h1 = (height + 1) // 2 if stride == 2 else height
  w1 = (width + 1) // 2 if stride == 2 else width
  p1 = padded // 2 if stride == 2 else padded
  tiles1 = (h1 * p1 + 31) // 32
  parts = [
    "V *m = (V *)dsp_ctx->vtcm;",
    "const uint8_t *ar = (const uint8_t *)$1;",
    f"V *x = m + {x_off}, *next = m + {next_off};",
    "V *start = m + 1440, *wide = m + 2880, *middle = m + 7200;",
    "V *low_buf = m + 11520, *pad_sc = m + 11648, *w_sp0 = m + 11904, *w_sp1 = m + 14144;",
    "DspDmaDesc pd[2] __attribute__((aligned(64)));",
    "V *pw_w = 0, *pw_b = 0;",
    "V *y = x;",
  ]
  if start_k:
    parts.append(f"int g_st = filter_post_2hvx(dsp_ctx, x, start, ar + {start_off}, w_sp0, pad_sc, {height}, {width}, {padded}, {in_ch}, {start_k}, 1);")
    parts.append(f"dma_pw_start(pd, ar + {exp_off}, w_sp1, {in_ch}, {wide_ch}, &pw_w, &pw_b);")
    parts.append("dsp_ctx->finish(g_st); dma_wait(&pd[1]); y = start;")
    parts.append(f"pointwise_2hvx(dsp_ctx, y, (const uint8_t *)pw_w, (const uint32_t *)pw_b, 0, wide, low_buf, {tiles0}, {in_ch}, {wide_ch});")
  else:
    parts.append(f"pw_layer_2hvx(dsp_ctx, y, 0, wide, ar + {exp_off}, w_sp0, low_buf, {tiles0}, {in_ch}, {wide_ch});")
  skip_expr = "x" if residual else "0"
  if mid_k:
    parts.append(f"int g_eg = activate_post_2hvx(dsp_ctx, wide, ar + {exp_gelu_off}, w_sp0 + 4, ar + {tbl_off}, w_sp0, {tiles0}, {wide_ch}, 0);")
    parts.append(f"DspDmaDesc md __attribute__((aligned(64))); dma_start(&md, ar + {mid_off}, w_sp1, ({wide_ch} * 3 + {wide_ch} * {mid_k} * ({mid_k} + 1)) * 128);")
    parts.append("dsp_ctx->finish(g_eg); dma_wait(&md);")
    parts.append(f"DspJob mj = {{0}}; mj.x = wide; mj.z = middle; mj.b = pad_sc; mj.p = w_sp1; mj.q = w_sp1 + {wide_ch} * 3; mj.height = {height}; mj.width = {padded}; mj.n = {width}; mj.tiles = {wide_ch}; mj.per = {mid_k};")
    parts.append(f"int m_after = ({width} != {padded}) ? dsp_ctx->post(dw_border_worker, &mj, {wide_ch}, 0, 0, 0, -1) : -1;")
    fn_name = ("dw5_s2" if mid_k == 5 else "dw3_s2") if stride == 2 else ("dw5_s1" if mid_k == 5 else "dw3_s1")
    parts.append(f"int g_mid = dsp_ctx->post({fn_name}, &mj, 2 * {wide_ch}, 0, 0, 0, m_after);")
    parts.append(f"DspDmaDesc gd[2] __attribute__((aligned(64))); dma_start(&gd[0], ar + {tbl_off}, w_sp0, 3 * 128); dma_chain(&gd[0], &gd[1], ar + {mid_gelu_off}, w_sp0 + 4, {wide_ch} * 5 * 128);")
    parts.append("dsp_ctx->finish(g_mid); dma_wait(&gd[1]); y = middle;")
    parts.append(f"DspJob gj = {{0}}; gj.z = y; gj.p = w_sp0 + 4; gj.q = w_sp0; gj.sites = {tiles1}; gj.tiles = {wide_ch};")
    parts.append(f"int g_mg = dsp_ctx->post(gelu_ch_worker, &gj, {wide_ch}, 0, 0, 0, -1);")
    parts.append(f"dma_pw_start(pd, ar + {out_off_w}, w_sp1, {wide_ch}, {out_ch}, &pw_w, &pw_b);")
    parts.append("dsp_ctx->finish(g_mg); dma_wait(&pd[1]);")
    parts.append(f"pointwise_2hvx(dsp_ctx, y, (const uint8_t *)pw_w, (const uint32_t *)pw_b, {skip_expr}, next, low_buf, {tiles1}, {wide_ch}, {out_ch});")
  else:
    parts.append(f"int g_eg = activate_post_2hvx(dsp_ctx, wide, ar + {exp_gelu_off}, w_sp0 + 4, ar + {tbl_off}, w_sp0, {tiles0}, {wide_ch}, 0);")
    parts.append(f"dma_pw_start(pd, ar + {out_off_w}, w_sp1, {wide_ch}, {out_ch}, &pw_w, &pw_b);")
    parts.append("dsp_ctx->finish(g_eg); dma_wait(&pd[1]); y = wide;")
    parts.append(f"pointwise_2hvx(dsp_ctx, y, (const uint8_t *)pw_w, (const uint32_t *)pw_b, {skip_expr}, next, low_buf, {tiles1}, {wide_ch}, {out_ch});")
  fxn = dsp_kernel(
    f"dm_blk_s{start_k}_w{wide_ch}_m{mid_k}_st{stride}_o{out_ch}_r{int(residual)}_x{x_off}_{exp_off}",
    toplevel=DM_COMMON_C,
    multi_hvx=True,
    body="\n".join(parts),
  )
  return Tensor.custom_kernel(tok, arena, fxn=fxn)[0]

def dm_final_pool(tok:Tensor, arena:Tensor, last_pw_off:int, last_gelu_off:int, tbl_off:int, steps_off:int, zero_off:int, x_off:int) -> Tensor:
  """Final DM 4->30 pointwise + GeLU + global average pool over 96 sites -> float32[960]."""
  feat = Tensor.empty(960, dtype=dtypes.float, device=tok.device)
  pool_c = DM_COMMON_C + r"""
static void dm_pool_worker(const DspJob *j, int worker, int c) {
  (void)worker;
  const V *codes = (const V *)j->x, *steps = (const V *)j->p, *zero = (const V *)j->q;
  const V low = Q6_V_vsplat_R(0xffff);
  V s = Q6_V_vzero();
  for (int t = 0; t < 3; t++)
    for (int i = 0; i < 16; i++) {
      V v = codes[(t * 30 + c) * 16 + i];
      s = Q6_Vw_vadd_VwVw(s, Q6_Vw_vadd_VwVw(Q6_V_vand_VV(v, low), Q6_Vuw_vlsr_VuwR(v, 16)));
    }
  s = Q6_Vw_vsub_VwVw(s, Q6_Vw_vsub_VwVw(maddf(zero[c], F(96.0f), F(MAGIC)), F(MAGIC)));
  ((V *)j->z)[c] = mulf(to_float(Q6_Vw_vasr_VwR(s, 1)), mulf(steps[c], F(2.0f)));
}
"""
  fxn = dsp_kernel(
    f"dm_final_pool_x{x_off}",
    toplevel=pool_c,
    multi_hvx=True,
    body=f"""
    V *m = (V *)dsp_ctx->vtcm;
    const uint8_t *ar = (const uint8_t *)$2;
    V *x = m + {x_off}, *wide = m + 2880, *low_buf = m + 11520, *w_sp = m + 11904;
    pw_layer_2hvx(dsp_ctx, x, 0, wide, ar + {last_pw_off}, w_sp, low_buf, 3, 4, 30);
    activate_2hvx(dsp_ctx, wide, ar + {last_gelu_off}, w_sp + 4, ar + {tbl_off}, w_sp, 3, 30, 0);
    DspJob pj = {{0}};
    pj.z = $0; pj.x = wide; pj.p = ar + {steps_off}; pj.q = ar + {zero_off};
    dsp_ctx->finish(dsp_ctx->post(dm_pool_worker, &pj, 30, 0, 0, 0, -1));
""",
  )
  return Tensor.custom_kernel(feat, tok, arena, fxn=fxn)[0]

def dm_head_stream_start(feat:Tensor, chunks:Tensor, sizes:Tensor, count:int) -> Tensor:
  """Prime the 3 x 512 KiB VTCM DMA stream for the DM float32 head (runs in FLAG_NEED_HVX)."""
  st = Tensor.empty(256, dtype=dtypes.uint8, device=feat.device)
  fxn = dsp_kernel(
    f"dm_head_stream_start_{count}",
    toplevel=DM_HEAD_STREAM_C,
    body=f"""
    DmWeightStream *s = (DmWeightStream *)$0;
    s->base = (const uint8_t *)$2; s->sizes = (const uint32_t *)$3;
    s->count = {count}; s->queued = 0; s->used = 0; s->offset = 0; s->vtcm = dsp_ctx->vtcm; s->tail = 0;
    for (int i = 0; i < DM_SLOTS; i++) dm_ws_queue(s);
    (void)$1;
""",
  )
  return Tensor.custom_kernel(st, feat, chunks, sizes, fxn=fxn)[0]

def dm_head_linear_stream(x:Tensor, stream_buf:Tensor, inputs:int, outputs:int, bits:int=16, act:str="none",
                          arena:Tensor|None=None, curve_off:int=0) -> tuple[Tensor, Tensor]:
  """Streamed float32 HMX linear layer (+ optional fused HVX GeLU or ReLU) for DM head."""
  planes = 2 if bits == 16 else 1
  out = Tensor.empty(outputs, dtype=dtypes.float, device=x.device)
  act_code = ""
  if act == "relu":
    act_code = f"for (int i = 0; i < {outputs // 32}; i++) ((V *)$0)[i] = POSITIVE_V(((V *)$0)[i]);"
  elif act == "gelu":
    act_code = f"hvx_rectify_buf((const V *)$0, (V *)$0, {outputs // 32}, (const V *)((const uint8_t *)$3 + {curve_off}));"
  fxn = dsp_kernel(
    f"dm_head_lin_{inputs}x{outputs}_b{bits}_{act}",
    toplevel=DM_HEAD_STREAM_C,
    body=f"""
    dm_matrix_stream(dsp_ctx, (DmWeightStream *)$2, (const float *)$1, (float *)$0, 1, {inputs}, {outputs}, {planes});
    {act_code}
""",
  )
  if arena is not None:
    res = Tensor.custom_kernel(out, x, stream_buf, arena, fxn=fxn)
  else:
    res = Tensor.custom_kernel(out, x, stream_buf, fxn=fxn)
  return res[0], res[2]

def dm_concat_calib(emb:Tensor, cam:Tensor, arena:Tensor, angles_off:int) -> Tensor:
  """Append normalized 3-angle camera calibration to 512-d embedding -> float32[576]."""
  out = Tensor.empty(576, dtype=dtypes.float, device=emb.device)
  fxn = dsp_kernel(
    "dm_concat_calib",
    toplevel=HVX_FLOAT_C,
    body=f"""
    float *o = (float *)$0;
    const float *e = (const float *)$1;
    const float *cal = (const float *)((const uint8_t *)$2 + 1536 + 48 + 3840 + 8);
    const float *ang = (const float *)((const uint8_t *)$3 + {angles_off});
    for (int i = 0; i < 16; i++) ((V *)o)[i] = ((const V *)e)[i];
    for (int i = 512; i < 576; i++) o[i] = i < 515 ? (cal[i - 512] - ang[i - 512]) * ang[i - 509] : 0.0f;
""",
  )
  return Tensor.custom_kernel(out, emb, cam, arena, fxn=fxn)[0]

def dm_pad_544_to_576(x:Tensor) -> Tensor:
  """Zero-pad float32[544] -> float32[576] (64-aligned for HMX)."""
  out = Tensor.empty(576, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    "dm_pad_544_to_576",
    toplevel=HVX_FLOAT_C,
    body="for (int i = 0; i < 17; i++) ((V *)$0)[i] = ((const V *)$1)[i]; ((V *)$0)[17] = Q6_V_vzero();",
  )
  return Tensor.custom_kernel(out, x, fxn=fxn)[0]

def dm_pack_output(logits:Tensor, emb:Tensor) -> Tensor:
  """Pack DM outputs: out[0:41] = logits[:41], out[41:553] = emb[:512]."""
  out = Tensor.empty(553, dtype=dtypes.float, device=logits.device)
  fxn = dsp_kernel(
    "dm_pack_output",
    toplevel=HVX_FLOAT_C,
    body="float *o = (float *)$0; const float *l = (const float *)$1, *e = (const float *)$2; "
         "for (int i = 0; i < 41; i++) o[i] = l[i]; for (int i = 0; i < 512; i++) o[41 + i] = e[i];",
  )
  return Tensor.custom_kernel(out, logits, emb, fxn=fxn)[0]
