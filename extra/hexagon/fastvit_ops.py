# Hexagon v68 custom kernels for FastViT 16-bit vision backbone (2xHVX + HMX + DMA).
# Runs the entire k-model FastViT vision encoder in 2 MiB VTCM and outputs float32[32, 1024].
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.dm_ops import DM_COMMON_C

FASTVIT_STATE_BYTES = 5 * 2 * 6 * 128 * 256 + 128  # 5-frame camera ring (1.92 MiB) + header

FASTVIT_C = DM_COMMON_C + r"""
enum { FV_CAMERA = 2 * 6 * 128 * 256, FV_STEM_ROWS = 64, FV_WSLOT = 768 };

typedef struct {
  int at;
  int pad[31];
  uint8_t frames[5][FV_CAMERA];
} FastViTState;

/* 2xHVX depthwise 3x3 / 7x7 (stride 1 or 2, multiplier times=1 or 2) */
static void fv_dw_worker(const DspJob *j, int worker, int i) {
  const int taps = j->n, stride = j->band, times = j->hidden;
  const int o = i / 2, pairs = (taps + 1) / 2, outputs = j->tiles * times, columns = j->width / 2;
  const int out_h = stride == 2 ? (j->height + 1) / 2 : j->height, out_cols = stride == 2 ? columns / 2 : columns;
  const int y0 = (i & 1) ? (out_h + 1) / 2 : 0, y1 = (i & 1) ? out_h : (out_h + 1) / 2;
  const DepthwiseChannels *ch = (const DepthwiseChannels *)j->p + o;
  V *pads = (V *)j->q + 8 * worker;
  for (int k = 0; k < 8; k++) pads[k] = Q6_V_vxor_VV(ch->pad, SIGN);
  const DwInputs inp = { (const V *)j->x, pads, j->height, columns, j->tiles, o / times };
  const V *w = (const V *)j->b + o * taps * pairs * 2;
  const V bias = ch->bias, shift = ch->shift;
  const int fast = (columns % (4 * stride)) == 0;
  for (int y = y0; y < y1; y++) {
    int x = 0;
    if (taps == 3 && stride == 1) {
      if (fast) { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 3, 1, 1, y * out_cols + x, outputs, o, bias, shift); }
      else { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 3, 1, 0, y * out_cols + x, outputs, o, bias, shift);
             for (; x < out_cols; x++) dw_sites(inp, w, (V *)j->z, y, x, 1, 3, 1, 0, y * out_cols + x, outputs, o, bias, shift); }
    } else if (taps == 3 && stride == 2) {
      if (fast) { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 3, 2, 1, y * out_cols + x, outputs, o, bias, shift); }
      else { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 3, 2, 0, y * out_cols + x, outputs, o, bias, shift);
             for (; x < out_cols; x++) dw_sites(inp, w, (V *)j->z, y, x, 1, 3, 2, 0, y * out_cols + x, outputs, o, bias, shift); }
    } else if (taps == 7 && stride == 1) {
      if (fast) { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 7, 1, 1, y * out_cols + x, outputs, o, bias, shift); }
      else { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 7, 1, 0, y * out_cols + x, outputs, o, bias, shift);
             for (; x < out_cols; x++) dw_sites(inp, w, (V *)j->z, y, x, 1, 7, 1, 0, y * out_cols + x, outputs, o, bias, shift); }
    } else {
      if (fast) { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 7, 2, 1, y * out_cols + x, outputs, o, bias, shift); }
      else { for (; x + 4 <= out_cols; x += 4) dw_sites(inp, w, (V *)j->z, y, x, 4, 7, 2, 0, y * out_cols + x, outputs, o, bias, shift);
             for (; x < out_cols; x++) dw_sites(inp, w, (V *)j->z, y, x, 1, 7, 2, 0, y * out_cols + x, outputs, o, bias, shift); }
    }
  }
}

__attribute__((target("no-hvx")))
static void fv_dw_2hvx(DspCtx *ctx, const V *in, V *out, const void *dw_ddr, V *w_vtcm, V *pads_vtcm,
                       int height, int width, int ch_tiles, int times, int taps, int stride) {
  const int outputs = ch_tiles * times;
  const int ch_vecs = outputs * 3, w_vecs = outputs * taps * (taps + 1);
  dma_to_vtcm(dw_ddr, w_vtcm, (uint32_t)((ch_vecs + w_vecs) * 128));
  DspJob j = {0};
  j.x = (void *)in; j.z = out; j.p = w_vtcm; j.b = w_vtcm + ch_vecs; j.q = pads_vtcm;
  j.height = height; j.width = width; j.tiles = ch_tiles; j.hidden = times; j.n = taps; j.band = stride;
  ctx->finish(ctx->post(fv_dw_worker, &j, 2 * outputs, 0, 0, 0, -1));
}

/* Stem0 3x3 stride-2 column builder (2xHVX workers) */
static V g_fv_above[8] __attribute__((aligned(128)));
static V g_fv_left[8] __attribute__((aligned(128)));
static int g_fv_masks_init = 0;
static V g_fv_col_buf[2][256 + 64] __attribute__((aligned(128)));
static struct {
  const uint8_t *images[24];
  const uint8_t *planes[24];
  V *slot[3];
  int y0;
} g_fv_stem;

__attribute__((target("no-hvx")))
static void fv_init_masks(void) {
  if (g_fv_masks_init) return;
  uint32_t *pa = (uint32_t *)g_fv_above, *pl = (uint32_t *)g_fv_left;
  for (unsigned i = 0; i < sizeof(g_fv_above) / 4; i++) { pa[i] = 0; pl[i] = 0; }
  for (int k = 0; k < 216; k++) {
    uint16_t *a = (uint16_t *)(g_fv_above + k / 32) + (k % 32) * 2;
    uint16_t *l = (uint16_t *)(g_fv_left + k / 32) + (k % 32) * 2;
    if (k % 9 < 3) a[0] = a[1] = 0x80;
    if (k % 3 == 0) l[0] = 0x80;
  }
  g_fv_masks_init = 1;
}

static void fv_copy_plane_worker(const DspJob *j, int worker, int i) {
  (void)j; (void)worker;
  const V *src = (const V *)g_fv_stem.images[i];
  V *dst = (V *)g_fv_stem.planes[i];
  for (int k = 0; k < 256; k++) dst[k] = src[k];
}

static void fv_columns3x3(const uint8_t *const planes[24], int y, V *out, int worker) {
  V *rows = g_fv_col_buf[worker & 1];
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
    V *first_half = rows + 256, *second_half = first_half + 32;
    const V *a = rows + t * 32;
    V *b = first_half;
    for (int stage = 0; stage < 5; stage++) {
      for (int i = 0; i < 16; i++) { VV w = Q6_W_vshuff_VVR(a[i + 16], a[i], -1); b[2 * i] = Q6_V_lo_W(w); b[2 * i + 1] = Q6_V_hi_W(w); }
      a = b; b = (b == first_half) ? second_half : first_half;
    }
    for (int v = 0; v < 32; v++) {
      VV w = Q6_W_vshuff_VVR(Q6_V_vror_VR(a[v], 32), a[v], -1);
      V first = Q6_V_lo_W(w), second = Q6_V_hi_W(w);
      out[(v / 8 * 8 + t) * 16 + (v % 8) * 2] = Q6_V_lo_W(Q6_W_vshuff_VVR(first, none, -1));
      out[(v / 8 * 8 + t) * 16 + (v % 8) * 2 + 1] = Q6_V_lo_W(Q6_W_vshuff_VVR(second, none, -1));
    }
  }
  for (int t = 0; t < 8; t++) {
    if (y == 0) for (int v = 0; v < 64; v++) out[(v / 16 * 8 + t) * 16 + (v % 16)] = Q6_V_vor_VV(out[(v / 16 * 8 + t) * 16 + (v % 16)], g_fv_above[t]);
    out[t * 16] = Q6_V_vor_VV(out[t * 16], g_fv_left[t]);
  }
}

static void fv_stem_batch_worker(const DspJob *j, int worker, int r) {
  (void)j;
  fv_columns3x3(g_fv_stem.planes, g_fv_stem.y0 + r, g_fv_stem.slot[r], worker);
}

static void fv_copy_vecs_worker(const DspJob *j, int worker, int i) {
  (void)worker;
  const int n = j->sites, from = n * i / 8, to = n * (i + 1) / 8;
  const HVX_UVector *src = (const HVX_UVector *)j->x; V *dst = (V *)j->z;
  for (int k = from; k < to; k++) dst[k] = src[k];
}

/* Chunked 2-pass HMX pointwise (double-buffered 2 x 768 vecs = 192 KiB at top of VTCM) + 2xHVX join_passes */
__attribute__((target("no-hvx")))
static void fv_spw_2hvx(DspCtx *ctx, const V *in, const V *skip, V *out, const void *pw_ddr,
                        V *bias_vtcm, V *slot_base, V *low_buf, int tiles, int in_tiles, int out_tiles) {
  const unsigned limit = (unsigned)in_tiles * 2048u - 1u;
  const int plane = EVEN(in_tiles) * 1024;
  const int per = (FV_WSLOT * 128) / (2 * plane);
  const uint8_t *src = (const uint8_t *)pw_ddr;
  const int b_bytes = out_tiles * 4 * 128;
  const uint8_t *w_ddr = src + b_bytes;

  V *words = (V *)(((uintptr_t)bias_vtcm + 2047u) & ~2047u);
  dma_to_vtcm(src, words, (uint32_t)b_bytes);

  DspDmaDesc dm[2] __attribute__((aligned(64)));
  int c0 = out_tiles < per ? out_tiles : per;
  dma_start(&dm[0], w_ddr, slot_base, (uint32_t)(c0 * 2 * plane));

  for (int i = 0; i < LOW_SLOTS; i++) g_low_busy[i] = 0;
  int base = dsp_load_acquire(ctx->tiles_done);
  DspJob j = {0};
  j.z = out; j.h = low_buf; j.x = (void *)skip; j.sites = tiles; j.tiles = out_tiles;
  int gid = ctx->post(join_passes_worker, &j, out_tiles * tiles, 1, base + 1, 1, -1);

  int count = 0, buf = 0;
  for (int n = 0; n < out_tiles; n += per, buf ^= 1) {
    const int cnt = out_tiles - n < per ? out_tiles - n : per;
    const int next_n = n + cnt;
    dma_wait(&dm[buf]);
    if (next_n < out_tiles) {
      const int next_cnt = out_tiles - next_n < per ? out_tiles - next_n : per;
      dma_start(&dm[buf ^ 1], w_ddr + (unsigned)next_n * (unsigned)(2 * plane),
                slot_base + (buf ^ 1) * FV_WSLOT, (uint32_t)(next_cnt * 2 * plane));
    }
    const uint8_t *w_vtcm = (const uint8_t *)(slot_base + buf * FV_WSLOT);
    for (int k = 0; k < cnt; k++) {
      const int ot = n + k;
      const uint8_t *w = w_vtcm + (unsigned)k * (unsigned)(2 * plane);
      for (int t = 0; t < tiles; t++, count++) {
        int slot = count % LOW_SLOTS;
        while (dsp_load_acquire(&g_low_busy[slot]) && !dsp_load_acquire(ctx->dead)) ctx->pause();
        const V *a = in + t * in_tiles * 16;
        V *y = out + (t * out_tiles + ot) * 16;
        V *l = low_buf + slot * 16;
        hmx_bias((const uint32_t *)words + ot * 128);
        hmx_dot(a, w, y, limit);
        hmx_bias((const uint32_t *)words + ot * 128 + 64);
        hmx_dot(a, w + plane, l, limit);
        __asm__ volatile("{ syncht }" ::: "memory");
        dsp_store_release(&g_low_busy[slot], 1);
        dsp_add_release(ctx->tiles_done, 1);
      }
    }
  }
  ctx->finish(gid);
}

/* Unpack final_conv (32 ch_tiles x 16 vecs u16 in HMX tile order) -> float32[32 sites, 1024 channels] */
static void fv_unpack_final_worker(const DspJob *j, int worker, int c) {
  (void)worker;
  const V *codes = (const V *)j->x + c * 16;
  const V step = ((const V *)j->p)[c];
  float *out = (float *)j->z;
  const V low = Q6_V_vsplat_R(0xffff), center = Q6_V_vsplat_R(32768);
  for (int i = 0; i < 16; i++) {
    V v = codes[i];
    V e = mulf(to_float(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(v, low), center)), step);
    V o = mulf(to_float(Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(v, 16), center)), step);
    *(V *)(out + (2 * i) * 1024 + c * 32) = e;
    *(V *)(out + (2 * i + 1) * 1024 + c * 32) = o;
  }
}

__attribute__((target("no-hvx")))
static void fastvit_reset_run(FastViTState *st) {
  st->at = 0;
  uint32_t *p = (uint32_t *)st->frames;
  for (unsigned i = 0; i < sizeof(st->frames) / 4; i++) p[i] = 0;
}

__attribute__((target("no-hvx")))
static void fastvit_forward_run(DspCtx *ctx, FastViTState *st, const uint8_t *pixels, float *out_f32,
                                const uint8_t *arena, const uint32_t *offs) {
  fv_init_masks();
  /* 1. Copy current camera frame into 5-frame ring via 2xHVX workers */
  uint8_t *now = st->frames[st->at];
  const uint8_t *old = st->frames[(st->at + 1) % 5];
  {
    DspJob jcp = {0}; jcp.x = (void *)pixels; jcp.z = now; jcp.sites = FV_CAMERA / 128;
    ctx->finish(ctx->post(fv_copy_vecs_worker, &jcp, 8, 0, 0, 0, -1));
  }
  st->at = (st->at + 1) % 5;

  V *const vtcm = (V *)ctx->vtcm;
  V *const slot_base = vtcm + (16384 - 2 * FV_WSLOT); /* top 192 KiB of 2 MiB VTCM */
  const uint8_t *tbl_ddr = arena + offs[0];
  int oi = 1;

  /* 2. Stem0: 24 -> 64, 3x3 stride 2 -> 64x128 sites (8192 vecs at vtcm+0) */
  V *x = vtcm;
  V *columns = x + 8192;                              /* 8192..8704 */
  V *low_buf = columns + 512;                         /* 8704..8832 */
  V *stem_w = low_buf + 128;                          /* 8832..9088 (2KB aligned) */
  V *stem_b = stem_w + 256;                           /* 9088..9096 */
  {
    const uint8_t *s0 = arena + offs[oi++];
    DspDmaDesc d[2] __attribute__((aligned(64)));
    dma_start(&d[0], s0, stem_b, 8 * 128);
    dma_chain(&d[0], &d[1], s0 + 8 * 128, stem_w, 256 * 128);
    for (int i = 0; i < 24; i++) {
      g_fv_stem.images[i] = ((i / 6) & 1 ? now : old) + ((i / 12) * 6 + (i % 6)) * 32768;
      g_fv_stem.planes[i] = (const uint8_t *)(vtcm + 9216 + i * 256);
    }
    DspJob jc = {0};
    ctx->finish(ctx->post(fv_copy_plane_worker, &jc, 24, 0, 0, 0, -1));
    dma_wait(&d[1]);

    g_fv_stem.slot[0] = columns;
    g_fv_stem.slot[1] = vtcm + 15360;
    g_fv_stem.slot[2] = vtcm + 15872;
    for (int y0 = 0; y0 < FV_STEM_ROWS; y0 += 3) {
      int cnt = FV_STEM_ROWS - y0 < 3 ? FV_STEM_ROWS - y0 : 3;
      g_fv_stem.y0 = y0;
      DspJob js = {0};
      ctx->finish(ctx->post(fv_stem_batch_worker, &js, cnt, 0, 0, 0, -1));
      for (int r = 0; r < cnt; r++) {
        pointwise_2hvx(ctx, g_fv_stem.slot[r], (const uint8_t *)stem_w, (const uint32_t *)stem_b,
                       0, x + (y0 + r) * 128, low_buf, 4, 8, 2);
      }
    }
  }
  /* Stem0 gelu -> Stem1 dw 3x3 s2 -> gelu -> Stem2 pw 1x1 -> gelu -> copy to vtcm+0 */
  V *a = x + 8192;                                    /* 8192..10240 */
  V *b = a + 2048;                                    /* 10240..12288 */
  low_buf = b + 2048;                                 /* 12288..12416 */
  V *pads = low_buf + 128;                            /* 12416..12432 */
  V *tbl = pads + 16;                                 /* 12432..12448 */
  V *w_vtcm = tbl + 16;                               /* 12448.. */
  activate_2hvx(ctx, x, arena + offs[oi++], w_vtcm, tbl_ddr, tbl, 256, 2, 1);
  fv_dw_2hvx(ctx, x, a, arena + offs[oi++], w_vtcm, pads, 64, 128, 2, 1, 3, 2);
  activate_2hvx(ctx, a, arena + offs[oi++], w_vtcm, tbl_ddr, tbl, 64, 2, 1);
  fv_spw_2hvx(ctx, a, 0, b, arena + offs[oi++], w_vtcm, slot_base, low_buf, 64, 2, 2);
  activate_2hvx(ctx, b, arena + offs[oi++], w_vtcm, tbl_ddr, tbl, 64, 2, 1);
  {
    DspJob jcp = {0}; jcp.x = b; jcp.z = vtcm; jcp.sites = 2048;
    ctx->finish(ctx->post(fv_copy_vecs_worker, &jcp, 8, 0, 0, 0, -1));
  }

  /* 3. Stages (2, 2, 6, 2): H=(32,16,8,4), W=(64,32,16,8), ch=(2,4,8,16) tiles */
  int height = 32, width = 64, ch = 2;
  static const int blocks[4] = {2, 2, 6, 2};
  for (int s = 0; s < 4; s++) {
    int tensor = height * width * ch / 2;
    x = vtcm;
    V *skip = x + tensor, *wide = skip + tensor, *hidden = wide + tensor;
    low_buf = hidden + 3 * tensor;
    pads = low_buf + 128;
    tbl = pads + 16;
    w_vtcm = tbl + 16;
    const int tiles = height * width / 32;

    if (s > 0) {
      V *ds_out = vtcm + 4 * tensor;
      V *ds_low = ds_out + 2 * tensor;
      V *ds_pads = ds_low + 128;
      V *ds_tbl = ds_pads + 16;
      V *ds_w = ds_tbl + 16;
      fv_dw_2hvx(ctx, x, ds_out, arena + offs[oi++], ds_w, ds_pads, height * 2, width * 2, ch / 2, 2, 7, 2);
      fv_spw_2hvx(ctx, ds_out, 0, x, arena + offs[oi++], ds_w, slot_base, ds_low, tiles, ch, ch);
      activate_2hvx(ctx, x, arena + offs[oi++], ds_w, tbl_ddr, ds_tbl, tiles, ch, 1);
    }
    for (int bi = 0; bi < blocks[s]; bi++) {
      fv_dw_2hvx(ctx, x, skip, arena + offs[oi++], w_vtcm, pads, height, width, ch, 1, 3, 1);
      fv_dw_2hvx(ctx, skip, wide, arena + offs[oi++], w_vtcm, pads, height, width, ch, 1, 7, 1);
      fv_spw_2hvx(ctx, wide, 0, hidden, arena + offs[oi++], w_vtcm, slot_base, low_buf, tiles, ch, ch * 3);
      activate_2hvx(ctx, hidden, arena + offs[oi++], w_vtcm, tbl_ddr, tbl, tiles, ch * 3, 1);
      fv_spw_2hvx(ctx, hidden, skip, x, arena + offs[oi++], w_vtcm, slot_base, low_buf, tiles, ch * 3, ch);
    }
    height /= 2; width /= 2; ch *= 2;
  }

  /* 4. Final depthwise 3x3 (512 -> 1024, times=2, 4x8 sites = 512 vecs) + unpack to float32[32, 1024] */
  V *last = vtcm + 512;
  pads = last + 512;
  w_vtcm = pads + 16;
  fv_dw_2hvx(ctx, vtcm, last, arena + offs[oi++], w_vtcm, pads, 4, 8, 16, 2, 3, 1);
  V *step_vtcm = w_vtcm;
  dma_to_vtcm(arena + offs[oi++], step_vtcm, 1024 * 4);
  DspJob ju = {0}; ju.x = last; ju.p = step_vtcm; ju.z = out_f32;
  ctx->finish(ctx->post(fv_unpack_final_worker, &ju, 32, 0, 0, 0, -1));
}
"""


def fastvit_reset(state: Tensor) -> Tensor:
  fxn = dsp_kernel("fastvit_reset", toplevel=FASTVIT_C, body="fastvit_reset_run((FastViTState *)$0);", multi_hvx=True)
  return Tensor.custom_kernel(state, fxn=fxn)[0]


def fastvit_forward(state: Tensor, pixels: Tensor, arena: Tensor, offs: Tensor) -> tuple[Tensor, Tensor]:
  out = Tensor.empty(32, 1024, dtype=dtypes.float, device=state.device)
  fxn = dsp_kernel(
    "fastvit_forward",
    toplevel=FASTVIT_C,
    body="fastvit_forward_run(dsp_ctx, (FastViTState *)$1, (const uint8_t *)$2, (float *)$0, (const uint8_t *)$3, (const uint32_t *)$4);",
    multi_hvx=True,
  )
  out_t, st_t = Tensor.custom_kernel(out, state, pixels, arena, offs, fxn=fxn)[:2]
  return out_t, st_t
