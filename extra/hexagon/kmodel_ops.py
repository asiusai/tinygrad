# Hexagon v68 custom 2xHVX + HMX kernels for k-model policy (ALL multi_hvx=True, zero mode switches):
# - KM_COMMON_C: register-resident HVX reductions, fast exp/sin/cos, 5-stage HVX vshuff K-packer, 3-op HVX V-packer
# - KM_LIN_C:    DMA-overlapped 2xHVX + HMX float32 linear with fused activation/residual/scale epilogue & on-the-fly pad
# - KM_ATTN_C:   3-buffer pipelined 2xHVX + HMX streaming KV attention (TS with exact masked-slot skip, PDH 33-token)
# - KM_MAP_C:    100% VTCM 2xHVX + 16-bit HMX NHWC map_encoder (conv0..3 + GroupNorm + SiLU LUT + AvgPool4)
# - KM_GLUE_C:   2xHVX LayerNorm, RMSNorm, SE+GeLU, token builder, PDH sinusoidal embed, SwiGLU, output pack + state advance
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.primitives import HMX_F32_C

# Persistent state layout (in float32 elements, all 128-byte aligned):
#   header:    32 f32 (hdr[0]=slot 0..7, hdr[1]=fq_head 0..31, hdr[2]=last_map_valid)
#   desire_q:  1088 f32 (132*8 padded)
#   feat_q:    32 * 32 * 512 = 524288 f32
#   mn_q:      32 * 128 = 4096 f32
#   k_w:       4 * 8 * 8 * 1024 = 262144 f32 (4096B/slot)
#   k_wd:      4 * 8 * 8 * 256  = 65536 f32  (1024B/slot)
#   v_w:       4 * 8 * 8 * 1024 = 262144 f32 (4096B/slot: t0_hi, t0_lo, t1_hi, t1_lo)
#   v_meta:    4 * 8 * 8 * 160  = 40960 f32  (sum_hi[64], sum_lo[64], sv, pad[31])
#   pdh_k_w:   4 * 9 * 1024     = 36864 f32  (slots 0..7 + live slot 8)
#   pdh_k_wd:  4 * 9 * 256      = 9216 f32
#   pdh_v_w:   4 * 9 * 1024     = 36864 f32
#   pdh_v_m:   4 * 9 * 160      = 5760 f32
#   last_map:  65536 f32 (bit-exact nav_map cache)
#   last_mout: 1024 f32
KMODEL_STATE_FLOATS = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864 + 9216 + 36864 + 5760 + 65536 + 1024

KM_COMMON_C = HMX_F32_C + r"""
enum {
  KM_OFF_HDR       = 0,
  KM_OFF_DESIRE    = 32,
  KM_OFF_FEAT      = 32 + 1088,
  KM_OFF_MN        = 32 + 1088 + 524288,
  KM_OFF_K_W       = 32 + 1088 + 524288 + 4096,
  KM_OFF_K_WD      = 32 + 1088 + 524288 + 4096 + 262144,
  KM_OFF_V_W       = 32 + 1088 + 524288 + 4096 + 262144 + 65536,
  KM_OFF_V_META    = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144,
  KM_OFF_PDH_K_W   = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960,
  KM_OFF_PDH_K_WD  = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864,
  KM_OFF_PDH_V_W   = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864 + 9216,
  KM_OFF_PDH_V_M   = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864 + 9216 + 36864,
  KM_OFF_LAST_MAP  = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864 + 9216 + 36864 + 5760,
  KM_OFF_LAST_MOUT = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864 + 9216 + 36864 + 5760 + 65536,
};

static inline void km_copy_v(void *dst, const void *src, int n_vecs) {
  V *d = (V *)dst; const HVX_UVector *s = (const HVX_UVector *)src;
  for (int i = 0; i < n_vecs; i++) d[i] = s[i];
}
static inline void km_zero_v(void *dst, int n_vecs) {
  V *d = (V *)dst; const V z = Q6_V_vzero();
  for (int i = 0; i < n_vecs; i++) d[i] = z;
}

/* Register-resident broadcast horizontal reductions (ZERO stack store-to-load stalls!) */
static inline V km_hsum_vec(V x) {
  x = addf(x, Q6_V_vror_VR(x, 64));
  x = addf(x, Q6_V_vror_VR(x, 32));
  x = addf(x, Q6_V_vror_VR(x, 16));
  x = addf(x, Q6_V_vror_VR(x, 8));
  x = addf(x, Q6_V_vror_VR(x, 4));
  return x;
}
static inline V km_hmax_vec(V x) {
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 64));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 32));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 16));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 8));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 4));
  return x;
}
static inline V km_expf(V x) {
  x = Q6_Vsf_vmax_VsfVsf(x, F(-87.0f));
  V z = mulf(x, F(1.4426950408889634f));
  V n = Q6_Vw_vsub_VwVw(addf(subf(z, F(0.5f)), F(MAGIC)), F(MAGIC));
  V f = subf(z, to_float(n));
  V p = maddf(F(0.009618129f), f, F(0.055504109f));
  p = maddf(p, f, F(0.240226507f));
  p = maddf(p, f, F(0.693147181f));
  p = maddf(p, f, F(1.0f));
  V exp2n = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n, Q6_V_vsplat_R(127)), 23);
  return mulf(p, exp2n);
}
static inline V km_sigmoid_v(V x) {
  V ax = ABS_V(x);
  V e = km_expf(Q6_V_vxor_VV(ax, Q6_V_vsplat_R(0x80000000)));
  V inv = reciprocal_vec(addf(F(1.0f), e));
  return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), mulf(e, inv), inv);
}

/* Vectorized Cody-Waite sin/cos for HVX (|err| < 1e-6) */
static inline void km_sincos_v(V x, V *s_out, V *c_out) {
  const V inv_pi2 = F(0.6366197723675814f);
  const V pi2_hi = F(1.5707963705062866f), pi2_lo = F(-4.3711390001862428e-8f);
  V kf = subf(addf(mulf(x, inv_pi2), F(MAGIC)), F(MAGIC));
  V ki = Q6_Vw_vsub_VwVw(addf(mulf(x, inv_pi2), F(MAGIC)), F(MAGIC));
  V r = subf(subf(x, mulf(kf, pi2_hi)), mulf(kf, pi2_lo));
  V r2 = mulf(r, r);
  V sp = maddf(F(-1.98412698e-4f), r2, F(8.33333333e-3f));
  sp = maddf(sp, r2, F(-1.66666667e-1f));
  V sv = maddf(mulf(r, r2), sp, r);
  V cp = maddf(F(2.48015873e-5f), r2, F(-1.38888889e-3f));
  cp = maddf(cp, r2, F(4.16666667e-2f));
  cp = maddf(cp, r2, F(-0.5f));
  V cv = maddf(r2, cp, F(1.0f));
  V q1 = Q6_V_vand_VV(ki, Q6_V_vsplat_R(1));
  V q2 = Q6_V_vand_VV(ki, Q6_V_vsplat_R(2));
  V sign_bit = Q6_V_vsplat_R(0x80000000);
  HVX_VectorPred odd = Q6_Q_vcmp_eq_VwVw(q1, Q6_V_vsplat_R(1));
  V s0 = Q6_V_vmux_QVV(odd, cv, sv);
  V c0 = Q6_V_vmux_QVV(odd, Q6_V_vxor_VV(sv, sign_bit), cv);
  HVX_VectorPred neg = Q6_Q_vcmp_eq_VwVw(q2, Q6_V_vsplat_R(2));
  *s_out = Q6_V_vmux_QVV(neg, Q6_V_vxor_VV(s0, sign_bit), s0);
  *c_out = Q6_V_vmux_QVV(neg, Q6_V_vxor_VV(c0, sign_bit), c0);
}

/* Inline 64-dim LayerNorm / RMSNorm on 2 HVX vectors (zero stack stalls!) */
static inline void km_ln64_2v(V x0, V x1, V w0, V w1, V b0, V b1, V *y0, V *y1) {
  V mu = mulf(km_hsum_vec(addf(x0, x1)), F(1.0f / 64.0f));
  V d0 = subf(x0, mu), d1 = subf(x1, mu);
  V vv = km_hsum_vec(SF(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d0, d0), Q6_Vqf32_vmpy_VsfVsf(d1, d1))));
  V rsd = roots_vec(maddf(vv, F(1.0f / 64.0f), F(1e-5f)));
  *y0 = maddf(mulf(d0, rsd), w0, b0);
  *y1 = maddf(mulf(d1, rsd), w1, b1);
}
static inline void km_rms64_2v(V x0, V x1, V w0, V w1, V *y0, V *y1) {
  V vv = km_hsum_vec(SF(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, x0), Q6_Vqf32_vmpy_VsfVsf(x1, x1))));
  V rsd = roots_vec(maddf(vv, F(1.0f / 64.0f), F(1e-5f)));
  *y0 = mulf(mulf(x0, rsd), w0);
  *y1 = mulf(mulf(x1, rsd), w1);
}

/* Helper: quantize rows with arbitrary valid_in <= pad_in (zero-pads tail on the fly!) */
static inline void km_quant_rows_pad(const float *in, int in_stride, int valid_in, int pad_in,
                                     V *engine, V *step, int r0, int r1) {
  const int kt = pad_in / 32;
  const int full_v = valid_in / 32, rem = valid_in & 31;
  const V sign = SIGN, magic = F(MAGIC), z = Q6_V_vzero();
  V tail_mask = z;
  if (rem) {
    uint32_t mb[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) mb[i] = (i < rem) ? 0xffffffffu : 0u;
    tail_mask = *(const V *)mb;
  }
  for (int r = r0; r < r1; r += 2) {
    const float *ra = in + r * in_stride;
    const float *rb = (r + 1 < r1) ? in + (r + 1) * in_stride : 0;
    const V absm = Q6_V_vsplat_R(0x7fffffff);
    V pa = F(1e-12f), pb = F(1e-12f);
    for (int k = 0; k < full_v; k++) {
      pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vand_VV(((const HVX_UVector *)ra)[k], absm));
      if (rb) pb = Q6_Vw_vmax_VwVw(pb, Q6_V_vand_VV(((const HVX_UVector *)rb)[k], absm));
    }
    if (rem) {
      V ta = Q6_V_vand_VV(((const HVX_UVector *)ra)[full_v], tail_mask);
      pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vand_VV(ta, absm));
      if (rb) {
        V tb = Q6_V_vand_VV(((const HVX_UVector *)rb)[full_v], tail_mask);
        pb = Q6_Vw_vmax_VwVw(pb, Q6_V_vand_VV(tb, absm));
      }
    }
    for (int rot = 64; rot >= 4; rot >>= 1) {
      pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vror_VR(pa, rot));
      pb = Q6_Vw_vmax_VwVw(pb, Q6_V_vror_VR(pb, rot));
    }
    step[r] = mulf(pa, F(1.0f / 32767.0f));
    if (r + 1 < r1) step[r + 1] = mulf(pb, F(1.0f / 32767.0f));
    const V ia = mulf(reciprocal_vec(pa), F(32767.0f));
    const V ib = mulf(reciprocal_vec(pb), F(32767.0f));
    for (int k = 0; k < kt; k++) {
      V va = (k < full_v) ? ((const HVX_UVector *)ra)[k] : (k == full_v && rem ? Q6_V_vand_VV(((const HVX_UVector *)ra)[k], tail_mask) : z);
      V vb = rb ? ((k < full_v) ? ((const HVX_UVector *)rb)[k] : (k == full_v && rem ? Q6_V_vand_VV(((const HVX_UVector *)rb)[k], tail_mask) : z)) : z;
      V x = maddf(va, ia, magic), y = rb ? maddf(vb, ib, magic) : magic;
      engine[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(y, x), sign);
    }
  }
}
"""

# ***** 1. DMA-Overlapped 2xHVX + HMX Linear with Fused Epilogue *****
KM_LIN_C = KM_COMMON_C + r"""
enum { KM_LIN_RING = 16 };
static volatile int g_km_lin_busy[KM_LIN_RING] __attribute__((aligned(64)));

static struct {
  const float *in, *add_src, *scale_vec;
  float *out;
  const V *curve;
  V *engine, *step;
  uint8_t *tiles;
  const uint8_t *w_words;
  int brows, nblk, in_f, pad_in, out_f, pad_out, planes;
  int act, add_mode, has_scale;
  int first_tile, chunk_tiles, per_job, slot_base;
} g_km_lin;

static void km_lin_quant_worker(const DspJob *j, int worker, int i) {
  (void)j; (void)worker;
  const int b = i >> 1, half = i & 1;
  const int rlen = g_km_lin.brows - b * 32 < 32 ? g_km_lin.brows - b * 32 : 32;
  const int mid = ((rlen + 1) / 2 + 1) & ~1;
  const int r0 = half ? mid : 0, r1 = half ? rlen : (mid < rlen ? mid : rlen);
  if (r0 >= r1) return;
  const int kt = g_km_lin.pad_in / 32;
  km_quant_rows_pad(g_km_lin.in + b * 32 * g_km_lin.in_f, g_km_lin.in_f, g_km_lin.in_f, g_km_lin.pad_in,
                    g_km_lin.engine + b * kt * 16, g_km_lin.step + b * 32, r0, r1);
}

static void km_lin_unpack_worker(const DspJob *j, int worker, int job_i) {
  (void)worker;
  const int first = j->band, count = j->tiles, per = j->per, nblk = j->hidden;
  const int slot_base = j->n;
  const uint8_t *words = (const uint8_t *)j->p;
  const int brows = g_km_lin.brows, out_f = g_km_lin.out_f, pad_out = g_km_lin.pad_out, planes = g_km_lin.planes;
  const int act = g_km_lin.act, add_mode = g_km_lin.add_mode, has_scale = g_km_lin.has_scale;
  const int full_out = (out_f == pad_out);
  Curve cv;
  if (act == 2) cv = curve_of(g_km_lin.curve);

  const int total_t = count * nblk;
  const int t0 = job_i * per, t1 = (t0 + per < total_t) ? (t0 + per) : total_t;
  for (int ti = t0; ti < t1; ti++) {
    const int n = ti / nblk, b = ti % nblk;
    const int col_tile = first + n;
    const int col0 = col_tile * 32;
    const int rlen = brows - b * 32 < 32 ? brows - b * 32 : 32;
    const int slot = (slot_base + ti) & (KM_LIN_RING - 1);
    const uint8_t *set = g_km_lin.tiles + slot * 6144;
    const uint8_t *tw = words + n * 1024;
    const V *step = g_km_lin.step + b * 32;
    const V sc = has_scale ? ((const HVX_UVector *)g_km_lin.scale_vec)[col_tile] : F(1.0f);
    for (int r = 0; r < rlen; r++) {
      V y = hmx_f32_unpack_row(set, tw, step[r], r, planes);
      if (act == 1) y = POSITIVE_V(y);
      else if (act == 2) y = subf(POSITIVE_V(y), eval_curve(ABS_V(y), &cv));
      if (has_scale && add_mode != 3) y = mulf(y, sc);
      if (add_mode == 1) y = addf(y, *(const HVX_UVector *)(g_km_lin.add_src + (b * 32 + r) * out_f + col0));
      else if (add_mode == 2) y = addf(y, *(const HVX_UVector *)(g_km_lin.add_src + col0));
      else if (add_mode == 3) y = maddf(y, sc, *(const HVX_UVector *)(g_km_lin.add_src + (b * 32 + r) * out_f + col0));
      if (full_out || col0 + 32 <= out_f) {
        *(HVX_UVector *)(g_km_lin.out + (b * 32 + r) * out_f + col0) = y;
      } else {
        float tmp[32] __attribute__((aligned(128)));
        *(V *)tmp = y;
        float *dst = g_km_lin.out + (b * 32 + r) * out_f + col0;
        for (int c = 0; col0 + c < out_f; c++) dst[c] = tmp[c];
      }
    }
    dsp_store_release(&g_km_lin_busy[slot], 0);
  }
}

__attribute__((noinline, target("no-hvx")))
static void km_hmx_linear_run(DspCtx *ctx, const float *in, float *out, const uint8_t *w_base, const uint32_t *w_sizes,
                              const V *curve, const float *add_src, const float *scale_vec,
                              int n_chunks, int rows, int in_f, int pad_in, int out_f, int pad_out,
                              int planes, int act, int add_mode, int has_scale) {
  enum { SLOT = 128 << 10, SLOTS = 8 };
  uint8_t *const vtcm = ctx->vtcm;
  const int kt = pad_in / 32, nt = pad_out / 32;
  const int per_chunk = SLOT / (kt * 1024 * planes + 1024);
  const int max_batch = (kt <= 48) ? 64 : 32;
  V *const engine = (V *)(vtcm + 1024 * 1024);          /* 1024..1216 KiB (192 KiB) */
  V *const step = (V *)(vtcm + 1216 * 1024);            /* 1216..1232 KiB */
  uint8_t *const tiles = vtcm + 1232 * 1024;            /* 1232..1328 KiB (2048B aligned for HMX!) */
  V *const curve_vtcm = (V *)(vtcm + 1328 * 1024);
  if (act == 2) dma_to_vtcm(curve, curve_vtcm, 512);

  g_km_lin.in_f = in_f; g_km_lin.pad_in = pad_in; g_km_lin.out_f = out_f; g_km_lin.pad_out = pad_out;
  g_km_lin.planes = planes; g_km_lin.act = act; g_km_lin.add_mode = add_mode; g_km_lin.has_scale = has_scale;
  g_km_lin.curve = curve_vtcm; g_km_lin.scale_vec = scale_vec;
  g_km_lin.engine = engine; g_km_lin.step = step; g_km_lin.tiles = tiles;

  for (int batch0 = 0; batch0 < rows; batch0 += max_batch) {
    const int brows = rows - batch0 < max_batch ? rows - batch0 : max_batch;
    const int nblk = (brows + 31) / 32;
    g_km_lin.in = in + batch0 * in_f;
    g_km_lin.out = out + batch0 * out_f;
    g_km_lin.add_src = (add_mode == 1 || add_mode == 3) ? (add_src + batch0 * out_f) : add_src;
    g_km_lin.brows = brows; g_km_lin.nblk = nblk;

    /* 1. Start weight DMA BEFORE HVX quantization so DDR->VTCM overlaps with 2xHVX quant! */
    DspDmaDesc dm[16] __attribute__((aligned(64)));
    DspDmaDesc *tail = 0;
    int queued = 0, used = 0, byte_off = 0;
    #define KM_Q_NEXT() do { \
      if (queued < n_chunks) { \
        int qi = queued++; volatile DspDmaDesc *d = &dm[qi & 15]; \
        if (qi == 0) dma_start(d, w_base + byte_off, vtcm + (qi % SLOTS) * SLOT, w_sizes[qi]); \
        else dma_chain(tail, d, w_base + byte_off, vtcm + (qi % SLOTS) * SLOT, w_sizes[qi]); \
        byte_off += w_sizes[qi]; tail = (DspDmaDesc *)d; \
      } \
    } while (0)
    for (int i = 0; i < SLOTS; i++) KM_Q_NEXT();

    DspJob jq = {0};
    const int q_jobs = (brows <= 2) ? 1 : (nblk * 2);
    const int q_gid = ctx->post(km_lin_quant_worker, &jq, q_jobs, 0, 0, 0, -1);
    for (int i = 0; i < KM_LIN_RING; i++) g_km_lin_busy[i] = 0;
    ctx->finish(q_gid);

    const int per_job = (brows <= 4) ? 4 : 1;
    int chunk_gids[64];
    int total_issued = 0;
    int c_idx = 0;

    for (int first = 0; first < nt; first += per_chunk, c_idx++) {
      const int count = nt - first < per_chunk ? nt - first : per_chunk;
      dma_wait(&dm[used & 15]);
      const uint8_t *w_slot = vtcm + (used % SLOTS) * SLOT;
      const uint8_t *words = w_slot + count * kt * 1024 * planes;
      const int total_t = count * nblk;
      const int n_jobs = (total_t + per_job - 1) / per_job;
      const int base = dsp_load_acquire(ctx->tiles_done);
      DspJob ju = {0};
      ju.p = words; ju.band = first; ju.tiles = count; ju.hidden = nblk; ju.per = per_job; ju.n = total_issued;
      chunk_gids[c_idx] = ctx->post(km_lin_unpack_worker, &ju, n_jobs, 1, base + 1, 1, -1);

      int in_job = 0;
      for (int n = 0; n < count; n++) {
        for (int b = 0; b < nblk; b++) {
          const int slot = total_issued & (KM_LIN_RING - 1);
          while (dsp_load_acquire(&g_km_lin_busy[slot]) && !dsp_load_acquire(ctx->dead)) ctx->pause();
          uint8_t *set = tiles + slot * 6144;
          if (planes == 2) hmx_sums16(engine + b * kt * 16, w_slot + n * kt * 2048, set, words + n * 1024, (unsigned)kt * 2048u - 1u, kt * 1024);
          else hmx_sums8(engine + b * kt * 16, w_slot + n * kt * 1024, set, words + n * 1024, (unsigned)kt * 2048u - 1u);
          __asm__ volatile("{ syncht }" ::: "memory");
          dsp_store_release(&g_km_lin_busy[slot], 1);
          total_issued++;
          in_job++;
          if (in_job == per_job || (n == count - 1 && b == nblk - 1)) {
            dsp_add_release(ctx->tiles_done, 1);
            in_job = 0;
          }
        }
      }
      used++;
      if (queued < n_chunks) {
        if (queued >= SLOTS) ctx->finish(chunk_gids[queued - SLOTS]);
        KM_Q_NEXT();
      }
    }
    while (used < queued) { dma_wait(&dm[used & 15]); used++; }
    for (int i = (c_idx > SLOTS ? c_idx - SLOTS : 0); i < c_idx; i++) ctx->finish(chunk_gids[i]);
    #undef KM_Q_NEXT
  }
}
"""

# ***** 2. 3-Buffer Pipelined 2xHVX + HMX Streaming KV Attention (TS + PDH) *****
KM_ATTN_C = KM_COMMON_C + r"""
/* 5-stage HVX vshuff K-tile packer: packs up to 32 rows of 64 f32 -> 4096B w_tile + 1024B wd_tile (ZERO scalar transpose!) */
static inline void km_pack_k_tile_hvx(const float *K_rows, int row_stride, int nrows,
                                      int norm_mode, V nw0, V nw1, V nb0, V nb1,
                                      uint8_t *w_tile, uint8_t *wd_tile) {
  const V magic = F(MAGIC), lim = Q6_V_vsplat_R(32639), nlim = Q6_V_vsplat_R(-32639);
  const V half = Q6_Vh_vsplat_R(128), ones = Q6_Vb_vsplat_R(1), absm = Q6_V_vsplat_R(0x7fffffff), zero = Q6_V_vzero();
  V a_hi[16], a_lo[16], b_tmp[16];
  float scales[32] __attribute__((aligned(128)));

  for (int r = 0; r < 16; r++) {
    V q_lo = zero, q_hi = zero;
    for (int p = 0; p < 2; p++) {
      int c = r + p * 16;
      if (c < nrows) {
        const HVX_UVector *rp = (const HVX_UVector *)(K_rows + c * row_stride);
        V v0 = rp[0], v1 = rp[1];
        if (norm_mode == 1) km_ln64_2v(v0, v1, nw0, nw1, nb0, nb1, &v0, &v1);
        else if (norm_mode == 2) km_rms64_2v(v0, v1, nw0, nw1, &v0, &v1);
        V pa = Q6_Vw_vmax_VwVw(Q6_Vw_vmax_VwVw(Q6_V_vand_VV(v0, absm), Q6_V_vand_VV(v1, absm)), F(1e-12f));
        for (int rot = 64; rot >= 4; rot >>= 1) pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vror_VR(pa, rot));
        V inv = mulf(reciprocal_vec(pa), F(32639.0f));
        float sb[32] __attribute__((aligned(128))); *(V *)sb = pa;
        scales[c] = sb[0] * (1.0f / 32639.0f) * 256.0f * 0.125f;
        V i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(v0, inv, magic), magic), lim), nlim);
        V i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(v1, inv, magic), magic), lim), nlim);
        V q64 = Q6_Vh_vpacke_VwVw(i1, i0);
        if (p == 0) q_lo = q64; else q_hi = q64;
      } else {
        scales[c] = 1e-12f;
      }
    }
    /* Pack row r (bytes 0..63) and row r+16 (bytes 64..127) into 1 vector each for hi and lo bytes! */
    a_hi[r] = Q6_Vb_vpacko_VhVh(Q6_Vh_vadd_VhVh(q_hi, half), Q6_Vh_vadd_VhVh(q_lo, half));
    a_lo[r] = Q6_Vb_vpacke_VhVh(q_hi, q_lo);
  }

  /* 4 stages of vshuff(-4) + 1 stage of 64-byte valign -> exact 16 HMX vectors (kg=0..7 tile 0, kg=8..15 tile 1)! */
  V *wh_out = (V *)w_tile;
  V *wl_out = (V *)(w_tile + 2048);
  V sum_hi = zero, sum_lo = zero;
  for (int plane = 0; plane < 2; plane++) {
    V *a = (plane == 0) ? a_hi : a_lo;
    V *b = b_tmp;
    for (int st = 0; st < 4; st++) {
      for (int i = 0; i < 8; i++) {
        VV w = Q6_W_vshuff_VVR(a[i + 8], a[i], -4);
        b[2 * i] = Q6_V_lo_W(w); b[2 * i + 1] = Q6_V_hi_W(w);
      }
      V *t = a; a = b; b = t;
    }
    V *dst = (plane == 0) ? wh_out : wl_out;
    V ssum = zero;
    for (int k = 0; k < 8; k++) {
      V u = a[k + 8], v = a[k];
      V lo = Q6_V_valign_VVR(u, Q6_V_vror_VR(v, 64), 64);
      V hi = Q6_V_valign_VVR(Q6_V_vror_VR(u, 64), v, 64);
      dst[2 * k] = lo; dst[2 * k + 1] = hi;
      ssum = Q6_Vw_vadd_VwVw(ssum, Q6_Vw_vrmpy_VbVb(lo, ones));
      ssum = Q6_Vw_vadd_VwVw(ssum, Q6_Vw_vrmpy_VbVb(hi, ones));
    }
    if (plane == 0) sum_hi = ssum; else sum_lo = ssum;
  }

  V *wd = (V *)wd_tile;
  V m128_h = Q6_Vw_vsub_VwVw(zero, Q6_Vw_vasl_VwR(sum_hi, 7));
  V m128_l = Q6_Vw_vsub_VwVw(zero, Q6_Vw_vasl_VwR(sum_lo, 7));
  wd[0] = Q6_V_vsplat_R(7 << 10);  wd[1] = Q6_Vw_vadd_VwVw(m128_h, Q6_V_vsplat_R(1 << 24));
  wd[2] = Q6_V_vsplat_R(16 << 10); wd[3] = m128_h;
  wd[4] = Q6_V_vsplat_R(11 << 10); wd[5] = Q6_Vw_vadd_VwVw(m128_l, Q6_V_vsplat_R(1 << 20));
  wd[6] = *(const V *)scales;      wd[7] = zero;
}

/* 3-op HVX vshuff V-slot packer (strided input from fused QKV!) */
static inline void km_pack_v_slot_strided(const float *V_rows, int row_stride, int nrows, uint8_t *slot_w, float *slot_meta) {
  const V absm = Q6_V_vsplat_R(0x7fffffff), magic = F(MAGIC);
  const V lim = Q6_V_vsplat_R(32639), nlim = Q6_V_vsplat_R(-32639);
  const V half = Q6_Vh_vsplat_R(128), ones = Q6_Vb_vsplat_R(1), zero = Q6_V_vzero();
  V mxv = F(1e-12f);
  for (int k = 0; k < nrows; k++) {
    const HVX_UVector *rp = (const HVX_UVector *)(V_rows + k * row_stride);
    mxv = Q6_Vw_vmax_VwVw(mxv, Q6_V_vand_VV(rp[0], absm));
    mxv = Q6_Vw_vmax_VwVw(mxv, Q6_V_vand_VV(rp[1], absm));
  }
  for (int rot = 64; rot >= 4; rot >>= 1) mxv = Q6_Vw_vmax_VwVw(mxv, Q6_V_vror_VR(mxv, rot));
  float mxb[32] __attribute__((aligned(128))); *(V *)mxb = mxv;
  float sv = mxb[0] * (1.0f / 32639.0f);
  V inv = mulf(reciprocal_vec(mxv), F(32639.0f));

  V *t0_hi = (V *)(slot_w + 0), *t0_lo = (V *)(slot_w + 1024);
  V *t1_hi = (V *)(slot_w + 2048), *t1_lo = (V *)(slot_w + 3072);
  V sh0 = zero, sh1 = zero, sl0 = zero, sl1 = zero;
  for (int g = 0; g < 8; g++) {
    V rh[4], rl[4];
    for (int u = 0; u < 4; u++) {
      int k = g * 4 + u;
      if (k < nrows) {
        const HVX_UVector *rp = (const HVX_UVector *)(V_rows + k * row_stride);
        V i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(rp[0], inv, magic), magic), lim), nlim);
        V i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(rp[1], inv, magic), magic), lim), nlim);
        V q64 = Q6_Vh_vpacke_VwVw(i1, i0);
        V qp = Q6_Vh_vadd_VhVh(q64, half);
        rh[u] = Q6_Vb_vpacko_VhVh(qp, qp);
        rl[u] = Q6_Vb_vpacke_VhVh(q64, q64);
      } else {
        rh[u] = zero; rl[u] = zero;
      }
    }
    V hp02 = Q6_V_lo_W(Q6_W_vshuff_VVR(rh[2], rh[0], -1));
    V hp13 = Q6_V_lo_W(Q6_W_vshuff_VVR(rh[3], rh[1], -1));
    VV hw = Q6_W_vshuff_VVR(hp13, hp02, -1);
    V h0 = Q6_V_lo_W(hw), h1 = Q6_V_hi_W(hw);
    t0_hi[g] = h0; t1_hi[g] = h1;
    sh0 = Q6_Vw_vadd_VwVw(sh0, Q6_Vw_vrmpy_VbVb(h0, ones));
    sh1 = Q6_Vw_vadd_VwVw(sh1, Q6_Vw_vrmpy_VbVb(h1, ones));

    V lp02 = Q6_V_lo_W(Q6_W_vshuff_VVR(rl[2], rl[0], -1));
    V lp13 = Q6_V_lo_W(Q6_W_vshuff_VVR(rl[3], rl[1], -1));
    VV lw = Q6_W_vshuff_VVR(lp13, lp02, -1);
    V l0 = Q6_V_lo_W(lw), l1 = Q6_V_hi_W(lw);
    t0_lo[g] = l0; t1_lo[g] = l1;
    sl0 = Q6_Vw_vadd_VwVw(sl0, Q6_Vw_vrmpy_VbVb(l0, ones));
    sl1 = Q6_Vw_vadd_VwVw(sl1, Q6_Vw_vrmpy_VbVb(l1, ones));
  }
  V *mp = (V *)slot_meta;
  mp[0] = sh0; mp[1] = sh1; mp[2] = sl0; mp[3] = sl1;
  slot_meta[128] = sv;
}

static inline void km_build_v_hmx(uint8_t *v_w, uint8_t *v_wd, float *sv_arr,
                                  const uint8_t *cached_vw, const float *cached_vm, int n_cached,
                                  const uint8_t *live_vw, const float *live_vm, int n_live, int kt_v) {
  const int plane = kt_v * 1024;
  V sh0 = Q6_V_vzero(), sh1 = Q6_V_vzero(), sl0 = Q6_V_vzero(), sl1 = Q6_V_vzero();
  for (int s = 0; s < kt_v; s++) {
    uint8_t *d0h = v_w + s * 1024, *d0l = v_w + plane + s * 1024;
    uint8_t *d1h = v_w + 2 * plane + s * 1024, *d1l = v_w + 3 * plane + s * 1024;
    if (s < n_cached) {
      const uint8_t *sw = cached_vw + s * 4096;
      const V *sm = (const V *)(cached_vm + s * 160);
      km_copy_v(d0h, sw + 0, 8); km_copy_v(d0l, sw + 1024, 8);
      km_copy_v(d1h, sw + 2048, 8); km_copy_v(d1l, sw + 3072, 8);
      sh0 = Q6_Vw_vadd_VwVw(sh0, sm[0]); sh1 = Q6_Vw_vadd_VwVw(sh1, sm[1]);
      sl0 = Q6_Vw_vadd_VwVw(sl0, sm[2]); sl1 = Q6_Vw_vadd_VwVw(sl1, sm[3]);
      sv_arr[s] = cached_vm[s * 160 + 128];
    } else if (s < n_cached + n_live) {
      int ls = s - n_cached;
      const uint8_t *sw = live_vw + ls * 4096;
      const V *sm = (const V *)(live_vm + ls * 160);
      km_copy_v(d0h, sw + 0, 8); km_copy_v(d0l, sw + 1024, 8);
      km_copy_v(d1h, sw + 2048, 8); km_copy_v(d1l, sw + 3072, 8);
      sh0 = Q6_Vw_vadd_VwVw(sh0, sm[0]); sh1 = Q6_Vw_vadd_VwVw(sh1, sm[1]);
      sl0 = Q6_Vw_vadd_VwVw(sl0, sm[2]); sl1 = Q6_Vw_vadd_VwVw(sl1, sm[3]);
      sv_arr[s] = live_vm[ls * 160 + 128];
    } else {
      km_zero_v(d0h, 8); km_zero_v(d0l, 8); km_zero_v(d1h, 8); km_zero_v(d1l, 8);
      sv_arr[s] = 0.0f;
    }
  }
  const V e0 = Q6_V_vsplat_R(7 << 10), e1 = Q6_V_vsplat_R(16 << 10), e2 = Q6_V_vsplat_R(11 << 10);
  const V c24 = Q6_V_vsplat_R(1 << 24), c20 = Q6_V_vsplat_R(1 << 20), scv = F(256.0f), zv = Q6_V_vzero();
  V sh[2] = {sh0, sh1}, sl[2] = {sl0, sl1};
  for (int nt = 0; nt < 2; nt++) {
    V *wd = (V *)(v_wd + nt * 1024);
    V m128_h = Q6_Vw_vsub_VwVw(zv, Q6_Vw_vasl_VwR(sh[nt], 7));
    V m128_l = Q6_Vw_vsub_VwVw(zv, Q6_Vw_vasl_VwR(sl[nt], 7));
    wd[0] = e0; wd[1] = Q6_Vw_vadd_VwVw(m128_h, c24);
    wd[2] = e1; wd[3] = m128_h;
    wd[4] = e2; wd[5] = Q6_Vw_vadd_VwVw(m128_l, c20);
    wd[6] = scv; wd[7] = zv;
  }
}

/* 3-ring-buffer VTCM head workspace: EVERY HMX array strictly 2048-byte aligned! */
typedef struct {
  uint8_t k_w[12 * 4096];          /*  49152 B (2048B aligned) */
  uint8_t k_wd[12 * 1024];         /*  12288 B (2048B aligned) */
  uint8_t v_w[4 * 11 * 1024];      /*  45056 B (2048B aligned) */
  uint8_t v_wd[2 * 1024];          /*   2048 B (2048B aligned) */
  uint8_t live_vw[2 * 4096];       /*   8192 B (2048B aligned) */
  float   live_vm[2 * 160];        /*   1280 B */
  float   sv_arr[32];              /*    128 B */
  uint8_t _pad_meta[640];          /*    640 B -> total 2048 B */
  V       q_eng[2 * 32];           /*   8192 B (2048B aligned) */
  V       q_step[64];              /*   8192 B (2048B aligned) */
  V       p_eng[2 * 11 * 16];      /*  45056 B (2048B aligned) */
  V       p_step[64];              /*   8192 B (2048B aligned) */
  uint8_t qk_tiles[2 * 11 * 6144]; /* 135168 B (2048B aligned) */
  uint8_t pv_tiles[2 * 2 * 6144];  /*  24576 B (2048B aligned) */
  float   scores[2 * 32 * 352];    /*  90112 B (2048B aligned) */
} KmHeadBuf; /* 438272 B (428 KiB) x 3 = 1284 KiB < 2048 KiB! */

static struct {
  float *state, *O;
  const float *qkv, *qn_w, *qn_b, *kn_w, *kn_b, *act_bias;
  KmHeadBuf *hb;
  int slot, layer, is_pdh;
} g_km_attn;

/* Quantize 32 rows of Q (from fused QKV) with inline LayerNorm/RMSNorm into q_eng + q_step */
static inline void km_norm_quant_q_block(const float *Q_base, int stride, int nrows,
                                         int norm_mode, V nw0, V nw1, V nb0, V nb1, V *eng, V *step) {
  const V sign = SIGN, magic = F(MAGIC), absm = Q6_V_vsplat_R(0x7fffffff), zero = Q6_V_vzero();
  for (int r = 0; r < nrows; r += 2) {
    const HVX_UVector *ra = (const HVX_UVector *)(Q_base + r * stride);
    V a0 = ra[0], a1 = ra[1];
    if (norm_mode == 1) km_ln64_2v(a0, a1, nw0, nw1, nb0, nb1, &a0, &a1);
    else if (norm_mode == 2) km_rms64_2v(a0, a1, nw0, nw1, &a0, &a1);
    V pa = Q6_Vw_vmax_VwVw(Q6_Vw_vmax_VwVw(Q6_V_vand_VV(a0, absm), Q6_V_vand_VV(a1, absm)), F(1e-12f));
    for (int rot = 64; rot >= 4; rot >>= 1) pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vror_VR(pa, rot));
    step[r] = mulf(pa, F(1.0f / 32767.0f));
    V ia = mulf(reciprocal_vec(pa), F(32767.0f));

    V b0 = zero, b1 = zero, ib = zero;
    if (r + 1 < nrows) {
      const HVX_UVector *rb = (const HVX_UVector *)(Q_base + (r + 1) * stride);
      b0 = rb[0]; b1 = rb[1];
      if (norm_mode == 1) km_ln64_2v(b0, b1, nw0, nw1, nb0, nb1, &b0, &b1);
      else if (norm_mode == 2) km_rms64_2v(b0, b1, nw0, nw1, &b0, &b1);
      V pb = Q6_Vw_vmax_VwVw(Q6_Vw_vmax_VwVw(Q6_V_vand_VV(b0, absm), Q6_V_vand_VV(b1, absm)), F(1e-12f));
      for (int rot = 64; rot >= 4; rot >>= 1) pb = Q6_Vw_vmax_VwVw(pb, Q6_V_vror_VR(pb, rot));
      step[r + 1] = mulf(pb, F(1.0f / 32767.0f));
      ib = mulf(reciprocal_vec(pb), F(32767.0f));
    }
    V xa0 = maddf(a0, ia, magic), yb0 = (r + 1 < nrows) ? maddf(b0, ib, magic) : magic;
    V xa1 = maddf(a1, ia, magic), yb1 = (r + 1 < nrows) ? maddf(b1, ib, magic) : magic;
    eng[0 * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(yb0, xa0), sign);
    eng[1 * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(yb1, xa1), sign);
  }
}

/* Worker: prep head h (2 parallel tasks: task 0 = Q + K + commit K; task 1 = V + commit V + build V HMX) */
static void km_ts_prep_worker(const DspJob *j, int worker, int task) {
  (void)worker;
  const int h = j->n, slot = g_km_attn.slot, layer = g_km_attn.layer;
  KmHeadBuf *b = &g_km_attn.hb[h % 3];
  const float *qkv = g_km_attn.qkv;
  if (task == 0) {
    V qw0 = ((const HVX_UVector *)g_km_attn.qn_w)[0], qw1 = ((const HVX_UVector *)g_km_attn.qn_w)[1];
    V qb0 = ((const HVX_UVector *)g_km_attn.qn_b)[0], qb1 = ((const HVX_UVector *)g_km_attn.qn_b)[1];
    km_norm_quant_q_block(qkv + h * 64,           1536, 32, 1, qw0, qw1, qb0, qb1, b->q_eng,      b->q_step);
    km_norm_quant_q_block(qkv + 32 * 1536 + h * 64, 1536, 32, 1, qw0, qw1, qb0, qb1, b->q_eng + 32, b->q_step + 32);

    uint8_t *kw_cache = (uint8_t *)(g_km_attn.state + KM_OFF_K_W) + layer * 8 * 8 * 4096;
    uint8_t *kwd_cache = (uint8_t *)(g_km_attn.state + KM_OFF_K_WD) + layer * 8 * 8 * 1024;
    km_copy_v(b->k_w, kw_cache + h * 8 * 4096, 8 * 32);
    km_copy_v(b->k_wd, kwd_cache + h * 8 * 1024, 8 * 8);
    V kw0 = ((const HVX_UVector *)g_km_attn.kn_w)[0], kw1 = ((const HVX_UVector *)g_km_attn.kn_w)[1];
    V kb0 = ((const HVX_UVector *)g_km_attn.kn_b)[0], kb1 = ((const HVX_UVector *)g_km_attn.kn_b)[1];
    km_pack_k_tile_hvx(qkv + 512 + h * 64,           1536, 32, 1, kw0, kw1, kb0, kb1, b->k_w + 8 * 4096, b->k_wd + 8 * 1024);
    km_pack_k_tile_hvx(qkv + 32 * 1536 + 512 + h * 64, 1536, 32, 1, kw0, kw1, kb0, kb1, b->k_w + 9 * 4096, b->k_wd + 9 * 1024);
    km_copy_v(kw_cache + (h * 8 + slot) * 4096, b->k_w + 8 * 4096, 32);
    km_copy_v(kwd_cache + (h * 8 + slot) * 1024, b->k_wd + 8 * 1024, 8);
  } else {
    uint8_t *vw_cache = (uint8_t *)(g_km_attn.state + KM_OFF_V_W) + layer * 8 * 8 * 4096;
    float *vm_cache = g_km_attn.state + KM_OFF_V_META + layer * 8 * 8 * 160;
    km_pack_v_slot_strided(qkv + 1024 + h * 64,           1536, 32, b->live_vw,        b->live_vm);
    km_pack_v_slot_strided(qkv + 32 * 1536 + 1024 + h * 64, 1536, 32, b->live_vw + 4096, b->live_vm + 160);
    km_build_v_hmx(b->v_w, b->v_wd, b->sv_arr, vw_cache + h * 8 * 4096, vm_cache + h * 8 * 160, 8, b->live_vw, b->live_vm, 2, 10);
    km_copy_v(vw_cache + (h * 8 + slot) * 4096, b->live_vw, 32);
    km_copy_v(vm_cache + (h * 8 + slot) * 160, b->live_vm, 5);
  }
}

/* Worker: TS softmax + quantize P for head h (2 parallel tasks: blk 0 = tok_k [0..31], blk 1 = tok_live [32..63]) */
static void km_ts_soft_worker(const DspJob *j, int worker, int blk) {
  (void)worker;
  const int h = j->n, slot = g_km_attn.slot;
  KmHeadBuf *b = &g_km_attn.hb[h % 3];
  float *scores = b->scores + blk * 32 * 320;
  const uint8_t *qkt = b->qk_tiles + blk * 10 * 6144;
  const V *qstep = b->q_step + blk * 32;
  const V zero = Q6_V_vzero();
  const float *ab = g_km_attn.act_bias;

  if (blk == 0) {
    /* tok_k: ONLY slots 0..slot-1 and slot 8 (self causal) are active! Slots slot..7 and 9 are strictly 0 after exp(-10000)! */
    for (int r = 0; r < 32; r++) {
      V *sr = (V *)(scores + r * 320);
      V mxv = F(-1e30f);
      for (int s = 0; s < slot; s++) {
        V sc = hmx_f32_unpack_row(qkt + s * 6144, b->k_wd + s * 1024, qstep[r], r, 2);
        sr[s] = sc; mxv = Q6_Vsf_vmax_VsfVsf(mxv, sc);
      }
      V sc8 = addf(hmx_f32_unpack_row(qkt + 8 * 6144, b->k_wd + 8 * 1024, qstep[r], r, 2), *(const HVX_UVector *)(ab + r * 64));
      sr[8] = sc8; mxv = Q6_Vsf_vmax_VsfVsf(mxv, sc8);
      V mx = km_hmax_vec(mxv);
      V sumv = zero;
      for (int s = 0; s < slot; s++) {
        V e = km_expf(subf(sr[s], mx)); sr[s] = e; sumv = Q6_Vqf32_vadd_Vqf32Vsf(sumv, e);
      }
      V e8 = km_expf(subf(sr[8], mx)); sr[8] = e8; sumv = Q6_Vqf32_vadd_Vqf32Vsf(sumv, e8);
      V inv = reciprocal_vec(km_hsum_vec(SF(sumv)));
      for (int s = 0; s < slot; s++) sr[s] = mulf(sr[s], mulf(inv, F(b->sv_arr[s])));
      for (int s = slot; s < 8; s++) sr[s] = zero;
      sr[8] = mulf(sr[8], mulf(inv, F(b->sv_arr[8])));
      sr[9] = zero;
    }
  } else {
    /* tok_live: ONLY slot == `slot` is masked out (-10000)! Slot 9 has causal act_bias[32+r, 32..63]! */
    for (int r = 0; r < 32; r++) {
      V *sr = (V *)(scores + r * 320);
      V mxv = F(-1e30f);
      for (int s = 0; s < 10; s++) {
        if (s == slot) continue;
        V sc = hmx_f32_unpack_row(qkt + s * 6144, b->k_wd + s * 1024, qstep[r], r, 2);
        if (s == 9) sc = addf(sc, *(const HVX_UVector *)(ab + (32 + r) * 64 + 32));
        sr[s] = sc; mxv = Q6_Vsf_vmax_VsfVsf(mxv, sc);
      }
      V mx = km_hmax_vec(mxv);
      V sumv = zero;
      for (int s = 0; s < 10; s++) {
        if (s == slot) continue;
        V e = km_expf(subf(sr[s], mx)); sr[s] = e; sumv = Q6_Vqf32_vadd_Vqf32Vsf(sumv, e);
      }
      V inv = reciprocal_vec(km_hsum_vec(SF(sumv)));
      for (int s = 0; s < 10; s++) {
        if (s == slot) sr[s] = zero;
        else sr[s] = mulf(sr[s], mulf(inv, F(b->sv_arr[s])));
      }
    }
  }
  hmx_f32_quant_rows(scores, b->p_eng + blk * 10 * 16, b->p_step + blk * 32, 32, 320);
}

/* Worker: unpack P@V for head h directly into O[64, 512] or O[33, 256] (2 parallel tasks: blk 0, blk 1) */
static void km_attn_unpack_worker(const DspJob *j, int worker, int blk) {
  (void)worker;
  const int h = j->n, is_pdh = g_km_attn.is_pdh;
  const int out_stride = is_pdh ? 256 : 512;
  const int rlen = is_pdh ? (blk == 0 ? 32 : 1) : 32;
  KmHeadBuf *b = &g_km_attn.hb[h % 3];
  const uint8_t *pvt = b->pv_tiles + blk * 2 * 6144;
  const V *pstep = b->p_step + blk * 32;
  for (int n = 0; n < 2; n++) {
    const uint8_t *tw = b->v_wd + n * 1024, *set = pvt + n * 6144;
    for (int r = 0; r < rlen; r++)
      ((V *)(g_km_attn.O + (blk * 32 + r) * out_stride + h * 64))[n] = hmx_f32_unpack_row(set, tw, pstep[r], r, 2);
  }
}

__attribute__((noinline, target("no-hvx")))
static void km_ts_attn_qkv_run(DspCtx *ctx, float *state, const float *qkv,
                               const float *qn_w, const float *qn_b, const float *kn_w, const float *kn_b,
                               const float *act_bias, float *O, int layer) {
  const int slot = ((const int32_t *)(state + KM_OFF_HDR))[0];
  KmHeadBuf *hb = (KmHeadBuf *)ctx->vtcm;
  g_km_attn.state = state; g_km_attn.O = O; g_km_attn.qkv = qkv;
  g_km_attn.qn_w = qn_w; g_km_attn.qn_b = qn_b; g_km_attn.kn_w = kn_w; g_km_attn.kn_b = kn_b;
  g_km_attn.act_bias = act_bias; g_km_attn.hb = hb; g_km_attn.slot = slot; g_km_attn.layer = layer; g_km_attn.is_pdh = 0;

  int prep_gid[8], soft_gid[8], unp_gid[8];
  for (int i = 0; i < 8; i++) prep_gid[i] = soft_gid[i] = unp_gid[i] = -1;

  DspJob jp = {0}; jp.n = 0;
  prep_gid[0] = ctx->post(km_ts_prep_worker, &jp, 2, 0, 0, 0, -1);

  for (int h = 0; h < 8; h++) {
    /* Start prepping h+1 immediately once its ring buffer (h+1)%3 is free */
    if (h + 1 < 8) {
      int prev_owner = (h + 1) - 3;
      DspJob jn = {0}; jn.n = h + 1;
      prep_gid[h + 1] = ctx->post(km_ts_prep_worker, &jn, 2, 0, 0, 0, prev_owner >= 0 ? unp_gid[prev_owner] : -1);
    }
    ctx->finish(prep_gid[h]);
    KmHeadBuf *b = &hb[h % 3];

    /* HMX Q@K^T for head h (skipping -10000 masked slots!) */
    for (int s = 0; s < slot; s++)
      hmx_sums16(b->q_eng, b->k_w + s * 4096, b->qk_tiles + s * 6144, b->k_wd + s * 1024, 2 * 2048u - 1u, 2048);
    hmx_sums16(b->q_eng, b->k_w + 8 * 4096, b->qk_tiles + 8 * 6144, b->k_wd + 8 * 1024, 2 * 2048u - 1u, 2048);

    uint8_t *qkt1 = b->qk_tiles + 10 * 6144;
    for (int s = 0; s < 10; s++) {
      if (s == slot) continue;
      hmx_sums16(b->q_eng + 32, b->k_w + s * 4096, qkt1 + s * 6144, b->k_wd + s * 1024, 2 * 2048u - 1u, 2048);
    }
    __asm__ volatile("{ syncht }" ::: "memory");

    DspJob js = {0}; js.n = h;
    soft_gid[h] = ctx->post(km_ts_soft_worker, &js, 2, 0, 0, 0, -1);

    /* Overlap HMX P@V of head h-1 while 2xHVX runs softmax(h) + prep(h+1)! */
    if (h > 0) {
      int g = h - 1;
      ctx->finish(soft_gid[g]);
      KmHeadBuf *bg = &hb[g % 3];
      for (int blk = 0; blk < 2; blk++)
        for (int n = 0; n < 2; n++)
          hmx_sums16(bg->p_eng + blk * 10 * 16, bg->v_w + n * 2 * 10240,
                     bg->pv_tiles + (blk * 2 + n) * 6144, bg->v_wd + n * 1024, 10u * 2048u - 1u, 10240);
      __asm__ volatile("{ syncht }" ::: "memory");
      DspJob ju = {0}; ju.n = g;
      unp_gid[g] = ctx->post(km_attn_unpack_worker, &ju, 2, 0, 0, 0, -1);
    }
  }
  /* Final head h=7 P@V */
  ctx->finish(soft_gid[7]);
  KmHeadBuf *b7 = &hb[7 % 3];
  for (int blk = 0; blk < 2; blk++)
    for (int n = 0; n < 2; n++)
      hmx_sums16(b7->p_eng + blk * 10 * 16, b7->v_w + n * 2 * 10240,
                 b7->pv_tiles + (blk * 2 + n) * 6144, b7->v_wd + n * 1024, 10u * 2048u - 1u, 10240);
  __asm__ volatile("{ syncht }" ::: "memory");
  DspJob ju7 = {0}; ju7.n = 7;
  unp_gid[7] = ctx->post(km_attn_unpack_worker, &ju7, 2, 0, 0, 0, -1);
  ctx->finish(unp_gid[6]);
  ctx->finish(unp_gid[7]);
}

/* PDH context update directly from raw ctx_kv[64, 512] (2xHVX across 4 heads!) */
static void km_pdh_ctx_worker(const DspJob *j, int worker, int h) {
  (void)worker;
  float *state = (float *)j->x;
  const float *ctx_kv = (const float *)j->p;
  const float *kn = (const float *)j->q;
  const int slot = j->n;
  V kw0 = ((const HVX_UVector *)kn)[0], kw1 = ((const HVX_UVector *)kn)[1], z = Q6_V_vzero();
  uint8_t *pkw = (uint8_t *)(state + KM_OFF_PDH_K_W);
  uint8_t *pkwd = (uint8_t *)(state + KM_OFF_PDH_K_WD);
  uint8_t *pvw = (uint8_t *)(state + KM_OFF_PDH_V_W);
  float *pvm = state + KM_OFF_PDH_V_M;

  km_pack_k_tile_hvx(ctx_kv + h * 64,            512, 32, 2, kw0, kw1, z, z, pkw + (h * 9 + slot) * 4096, pkwd + (h * 9 + slot) * 1024);
  km_pack_k_tile_hvx(ctx_kv + 32 * 512 + h * 64, 512, 32, 2, kw0, kw1, z, z, pkw + (h * 9 + 8) * 4096,    pkwd + (h * 9 + 8) * 1024);
  km_pack_v_slot_strided(ctx_kv + 256 + h * 64,            512, 32, pvw + (h * 9 + slot) * 4096, pvm + (h * 9 + slot) * 160);
  km_pack_v_slot_strided(ctx_kv + 32 * 512 + 256 + h * 64, 512, 32, pvw + (h * 9 + 8) * 4096,    pvm + (h * 9 + 8) * 160);
}

__attribute__((noinline, target("no-hvx")))
static void km_pdh_ctx_update_kv_run(DspCtx *ctx, float *state, const float *ctx_kv, const float *ctx_knorm) {
  DspJob j = {0};
  j.x = state; j.p = ctx_kv; j.q = ctx_knorm;
  j.n = ((const int32_t *)(state + KM_OFF_HDR))[0];
  ctx->finish(ctx->post(km_pdh_ctx_worker, &j, 4, 0, 0, 0, -1));
}

/* PDH attention (33 active tokens, 321 KV cols -> 11 tiles, 4 heads pipelined 2xHVX + HMX!) */
static void km_pdh_prep_worker(const DspJob *j, int worker, int task) {
  (void)worker;
  const int h = j->n;
  KmHeadBuf *b = &g_km_attn.hb[h % 3];
  const float *qkv = g_km_attn.qkv;
  const V z = Q6_V_vzero();
  if (task == 0) {
    V qw0 = ((const HVX_UVector *)g_km_attn.qn_w)[0], qw1 = ((const HVX_UVector *)g_km_attn.qn_w)[1];
    km_norm_quant_q_block(qkv + h * 64,           768, 32, 2, qw0, qw1, z, z, b->q_eng,      b->q_step);
    km_norm_quant_q_block(qkv + 32 * 768 + h * 64, 768, 1,  2, qw0, qw1, z, z, b->q_eng + 32, b->q_step + 32);

    const uint8_t *pkw = (const uint8_t *)(g_km_attn.state + KM_OFF_PDH_K_W);
    const uint8_t *pkwd = (const uint8_t *)(g_km_attn.state + KM_OFF_PDH_K_WD);
    km_copy_v(b->k_w, pkw + h * 9 * 4096, 9 * 32);
    km_copy_v(b->k_wd, pkwd + h * 9 * 1024, 9 * 8);
    V kw0 = ((const HVX_UVector *)g_km_attn.kn_w)[0], kw1 = ((const HVX_UVector *)g_km_attn.kn_w)[1];
    km_pack_k_tile_hvx(qkv + 256 + h * 64,           768, 32, 2, kw0, kw1, z, z, b->k_w + 9 * 4096,  b->k_wd + 9 * 1024);
    km_pack_k_tile_hvx(qkv + 32 * 768 + 256 + h * 64, 768, 1,  2, kw0, kw1, z, z, b->k_w + 10 * 4096, b->k_wd + 10 * 1024);
  } else {
    const uint8_t *pvw = (const uint8_t *)(g_km_attn.state + KM_OFF_PDH_V_W);
    const float *pvm = g_km_attn.state + KM_OFF_PDH_V_M;
    km_pack_v_slot_strided(qkv + 512 + h * 64,           768, 32, b->live_vw,        b->live_vm);
    km_pack_v_slot_strided(qkv + 32 * 768 + 512 + h * 64, 768, 1,  b->live_vw + 4096, b->live_vm + 160);
    km_build_v_hmx(b->v_w, b->v_wd, b->sv_arr, pvw + h * 9 * 4096, pvm + h * 9 * 160, 9, b->live_vw, b->live_vm, 2, 11);
  }
}

static void km_pdh_soft_worker(const DspJob *j, int worker, int blk) {
  (void)worker;
  const int h = j->n, rlen = (blk == 0) ? 32 : 1;
  KmHeadBuf *b = &g_km_attn.hb[h % 3];
  float *scores = b->scores + blk * 32 * 352;
  const uint8_t *qkt = b->qk_tiles + blk * 11 * 6144;
  const V *qstep = b->q_step + blk * 32;
  const V zero = Q6_V_vzero();
  /* Tile 10 has only lane 0 valid (col 320); lanes 1..31 are masked (-1e30) */
  float m10_arr[32] __attribute__((aligned(128)));
  m10_arr[0] = 0.0f;
  for (int i = 1; i < 32; i++) m10_arr[i] = -1e30f;
  const V mask10 = *(const V *)m10_arr;

  for (int r = 0; r < rlen; r++) {
    V *sr = (V *)(scores + r * 352);
    V mxv = F(-1e30f);
    for (int s = 0; s < 10; s++) {
      V sc = hmx_f32_unpack_row(qkt + s * 6144, b->k_wd + s * 1024, qstep[r], r, 2);
      sr[s] = sc; mxv = Q6_Vsf_vmax_VsfVsf(mxv, sc);
    }
    V sc10 = addf(hmx_f32_unpack_row(qkt + 10 * 6144, b->k_wd + 10 * 1024, qstep[r], r, 2), mask10);
    sr[10] = sc10; mxv = Q6_Vsf_vmax_VsfVsf(mxv, sc10);
    V mx = km_hmax_vec(mxv);
    V sumv = zero;
    for (int s = 0; s < 11; s++) {
      V e = km_expf(subf(sr[s], mx)); sr[s] = e; sumv = Q6_Vqf32_vadd_Vqf32Vsf(sumv, e);
    }
    V inv = reciprocal_vec(km_hsum_vec(SF(sumv)));
    for (int s = 0; s < 11; s++) sr[s] = mulf(sr[s], mulf(inv, F(b->sv_arr[s])));
  }
  hmx_f32_quant_rows(scores, b->p_eng + blk * 11 * 16, b->p_step + blk * 32, rlen, 352);
}

__attribute__((noinline, target("no-hvx")))
static void km_pdh_attn_qkv_run(DspCtx *ctx, const float *state, const float *pqkv,
                                const float *qn, const float *kn, float *O) {
  KmHeadBuf *hb = (KmHeadBuf *)ctx->vtcm;
  g_km_attn.state = (float *)state; g_km_attn.O = O; g_km_attn.qkv = pqkv;
  g_km_attn.qn_w = qn; g_km_attn.kn_w = kn; g_km_attn.hb = hb; g_km_attn.is_pdh = 1;

  int prep_gid[4], soft_gid[4], unp_gid[4];
  for (int i = 0; i < 4; i++) prep_gid[i] = soft_gid[i] = unp_gid[i] = -1;

  DspJob jp = {0}; jp.n = 0;
  prep_gid[0] = ctx->post(km_pdh_prep_worker, &jp, 2, 0, 0, 0, -1);

  for (int h = 0; h < 4; h++) {
    if (h + 1 < 4) {
      int prev_owner = (h + 1) - 3;
      DspJob jn = {0}; jn.n = h + 1;
      prep_gid[h + 1] = ctx->post(km_pdh_prep_worker, &jn, 2, 0, 0, 0, prev_owner >= 0 ? unp_gid[prev_owner] : -1);
    }
    ctx->finish(prep_gid[h]);
    KmHeadBuf *b = &hb[h % 3];
    for (int blk = 0; blk < 2; blk++) {
      uint8_t *qkt = b->qk_tiles + blk * 11 * 6144;
      for (int s = 0; s < 11; s++)
        hmx_sums16(b->q_eng + blk * 32, b->k_w + s * 4096, qkt + s * 6144, b->k_wd + s * 1024, 2 * 2048u - 1u, 2048);
    }
    __asm__ volatile("{ syncht }" ::: "memory");
    DspJob js = {0}; js.n = h;
    soft_gid[h] = ctx->post(km_pdh_soft_worker, &js, 2, 0, 0, 0, -1);

    if (h > 0) {
      int g = h - 1;
      ctx->finish(soft_gid[g]);
      KmHeadBuf *bg = &hb[g % 3];
      for (int blk = 0; blk < 2; blk++)
        for (int n = 0; n < 2; n++)
          hmx_sums16(bg->p_eng + blk * 11 * 16, bg->v_w + n * 2 * 11264,
                     bg->pv_tiles + (blk * 2 + n) * 6144, bg->v_wd + n * 1024, 11u * 2048u - 1u, 11264);
      __asm__ volatile("{ syncht }" ::: "memory");
      DspJob ju = {0}; ju.n = g;
      unp_gid[g] = ctx->post(km_attn_unpack_worker, &ju, 2, 0, 0, 0, -1);
    }
  }
  ctx->finish(soft_gid[3]);
  KmHeadBuf *b3 = &hb[3 % 3];
  for (int blk = 0; blk < 2; blk++)
    for (int n = 0; n < 2; n++)
      hmx_sums16(b3->p_eng + blk * 11 * 16, b3->v_w + n * 2 * 11264,
                 b3->pv_tiles + (blk * 2 + n) * 6144, b3->v_wd + n * 1024, 11u * 2048u - 1u, 11264);
  __asm__ volatile("{ syncht }" ::: "memory");
  DspJob ju3 = {0}; ju3.n = 3;
  unp_gid[3] = ctx->post(km_attn_unpack_worker, &ju3, 2, 0, 0, 0, -1);
  ctx->finish(unp_gid[2]);
  ctx->finish(unp_gid[3]);
}
"""

# ***** 3. 100% VTCM 2xHVX + 16-bit HMX NHWC Map Encoder *****
KM_MAP_C = KM_COMMON_C + r"""
static struct {
  const float *nav_map, *w0, *gn, *zero_out;
  float *state, *out_1024;
  float *b0, *b1;
  uint8_t *w_vtcm, *tiles;
  const uint8_t *wd_vtcm;
  V *engine, *step, *silu_vtcm;
  float *patch, *gn_partials;
  int in_c, out_c, H, W, oH, oW, K_pad, kt, nt, G;
  const float *conv_in;
  float *conv_out;
  const float *gn_w, *gn_b;
  uint32_t nz_flag[2], diff_flag[2];
  float gn_mu[64], gn_sc[64], gn_bi[64];
} g_km_map;

static void km_map_check_worker(const DspJob *j, int worker, int i) {
  (void)worker;
  const int off = i * 1024;
  const V *mv = (const V *)g_km_map.nav_map + off;
  const V *lv = (const V *)(g_km_map.state + KM_OFF_LAST_MAP) + off;
  const int check_cache = j->n;
  V acc = Q6_V_vzero(), diff = Q6_V_vzero();
  for (int k = 0; k < 1024; k++) {
    V v = mv[k];
    acc = Q6_V_vor_VV(acc, v);
    if (check_cache) diff = Q6_V_vor_VV(diff, Q6_V_vxor_VV(v, lv[k]));
  }
  uint32_t tmp[32] __attribute__((aligned(128)));
  *(V *)tmp = acc;
  uint32_t nz = 0; for (int k = 0; k < 32; k++) nz |= tmp[k];
  g_km_map.nz_flag[i] = nz;
  if (check_cache) {
    *(V *)tmp = diff;
    uint32_t df = 0; for (int k = 0; k < 32; k++) df |= tmp[k];
    g_km_map.diff_flag[i] = df;
  }
}

static void km_map_copy_worker(const DspJob *j, int worker, int i) {
  (void)worker;
  if (j->n == 0) {
    km_copy_v(g_km_map.out_1024, j->p, 32);
  } else {
    const int off = i * 1024;
    km_copy_v(g_km_map.state + KM_OFF_LAST_MAP + off * 32, g_km_map.nav_map + off * 32, 1024);
    if (i == 0) km_copy_v(g_km_map.state + KM_OFF_LAST_MOUT, g_km_map.out_1024, 32);
  }
}

/* Conv0 (1->16, 256x256 -> 128x128 NHWC in VTCM b0) with 4-stage HVX vshuff 16x32 -> 32x16 transpose! */
static void km_map_conv0_worker(const DspJob *j, int worker, int half) {
  (void)j; (void)worker;
  const int y0 = half * 64, y1 = y0 + 64;
  const float *in = g_km_map.nav_map, *w0 = g_km_map.w0;
  V *out_v = (V *)g_km_map.b0;
  const V zero = Q6_V_vzero(), scv = F(1.0f / 255.0f);
  V a[16], b[16];
  for (int oy = y0; oy < y1; oy++) {
    const V *r0 = (oy > 0) ? (const V *)(in + (2 * oy - 1) * 256) : 0;
    const V *r1 = (const V *)(in + (2 * oy) * 256);
    const V *r2 = (const V *)(in + (2 * oy + 1) * 256);
    for (int blk = 0; blk < 4; blk++) {
      V c0, o0, l0, c1, o1, l1, c2, o2, l2;
      if (r0) {
        V po0 = (blk > 0) ? Q6_V_hi_W(Q6_W_vdeal_VVR(r0[2 * blk - 1], r0[2 * blk - 2], -4)) : zero;
        VV d0 = Q6_W_vdeal_VVR(r0[2 * blk + 1], r0[2 * blk], -4);
        c0 = Q6_V_lo_W(d0); o0 = Q6_V_hi_W(d0); l0 = Q6_V_vlalign_VVR(o0, po0, 4);
      } else { c0 = o0 = l0 = zero; }
      {
        V po1 = (blk > 0) ? Q6_V_hi_W(Q6_W_vdeal_VVR(r1[2 * blk - 1], r1[2 * blk - 2], -4)) : zero;
        VV d1 = Q6_W_vdeal_VVR(r1[2 * blk + 1], r1[2 * blk], -4);
        c1 = Q6_V_lo_W(d1); o1 = Q6_V_hi_W(d1); l1 = Q6_V_vlalign_VVR(o1, po1, 4);
      }
      {
        V po2 = (blk > 0) ? Q6_V_hi_W(Q6_W_vdeal_VVR(r2[2 * blk - 1], r2[2 * blk - 2], -4)) : zero;
        VV d2 = Q6_W_vdeal_VVR(r2[2 * blk + 1], r2[2 * blk], -4);
        c2 = Q6_V_lo_W(d2); o2 = Q6_V_hi_W(d2); l2 = Q6_V_vlalign_VVR(o2, po2, 4);
      }
      l0 = mulf(l0, scv); c0 = mulf(c0, scv); o0 = mulf(o0, scv);
      l1 = mulf(l1, scv); c1 = mulf(c1, scv); o1 = mulf(o1, scv);
      l2 = mulf(l2, scv); c2 = mulf(c2, scv); o2 = mulf(o2, scv);
      for (int oc = 0; oc < 16; oc++) {
        const float *w = w0 + oc * 9;
        V acc = Q6_Vqf32_vmpy_VsfVsf(l0, F(w[0]));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(c0, F(w[1])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(o0, F(w[2])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(l1, F(w[3])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(c1, F(w[4])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(o1, F(w[5])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(l2, F(w[6])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(c2, F(w[7])));
        acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, Q6_Vqf32_vmpy_VsfVsf(o2, F(w[8])));
        a[oc] = SF(acc);
      }
      /* 4-stage vshuff(-4): [16 ch, 32 px] -> [32 px, 16 ch] (16 NHWC vectors of 2 pixels each) */
      V *pa = a, *pb = b;
      for (int st = 0; st < 4; st++) {
        for (int i = 0; i < 8; i++) {
          VV w = Q6_W_vshuff_VVR(pa[i + 8], pa[i], -4);
          pb[2 * i] = Q6_V_lo_W(w); pb[2 * i + 1] = Q6_V_hi_W(w);
        }
        V *t = pa; pa = pb; pb = t;
      }
      V *dst = out_v + oy * 64 + blk * 16;
      for (int i = 0; i < 16; i++) dst[i] = pa[i];
    }
  }
}

/* 2xHVX NHWC GroupNorm + SiLU LUT (supports C=16, 32, 64 in VTCM!) */
static void km_map_gn_pass1_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int C = j->tiles, nvecs = j->sites;
  const V *x = (const V *)j->x;
  const int v0 = half * (nvecs / 2), v1 = v0 + (nvecs / 2);
  V *out = (V *)(g_km_map.gn_partials + half * 64);
  if (C <= 32) {
    V s = Q6_V_vzero();
    for (int i = v0; i < v1; i++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, x[i]);
    out[0] = SF(s);
  } else {
    V s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
    for (int i = v0; i < v1; i += 2) {
      s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, x[i]);
      s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, x[i + 1]);
    }
    out[0] = SF(s0); out[1] = SF(s1);
  }
}

static void km_map_gn_pass2_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int C = j->tiles, nvecs = j->sites;
  const V *x = (const V *)j->x;
  const int v0 = half * (nvecs / 2), v1 = v0 + (nvecs / 2);
  V *out = (V *)(g_km_map.gn_partials + half * 64);
  const V mu0 = ((const HVX_UVector *)g_km_map.gn_mu)[0];
  if (C <= 32) {
    V vv = Q6_V_vzero();
    for (int i = v0; i < v1; i++) {
      V d = subf(x[i], mu0);
      vv = Q6_Vqf32_vadd_Vqf32Vqf32(vv, Q6_Vqf32_vmpy_VsfVsf(d, d));
    }
    out[0] = SF(vv);
  } else {
    const V mu1 = ((const HVX_UVector *)g_km_map.gn_mu)[1];
    V vv0 = Q6_V_vzero(), vv1 = Q6_V_vzero();
    for (int i = v0; i < v1; i += 2) {
      V d0 = subf(x[i], mu0), d1 = subf(x[i + 1], mu1);
      vv0 = Q6_Vqf32_vadd_Vqf32Vqf32(vv0, Q6_Vqf32_vmpy_VsfVsf(d0, d0));
      vv1 = Q6_Vqf32_vadd_Vqf32Vqf32(vv1, Q6_Vqf32_vmpy_VsfVsf(d1, d1));
    }
    out[0] = SF(vv0); out[1] = SF(vv1);
  }
}

static void km_map_gn_pass3_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int C = j->tiles, nvecs = j->sites;
  V *x = (V *)j->x;
  const int v0 = half * (nvecs / 2), v1 = v0 + (nvecs / 2);
  const Curve cv = curve_of(g_km_map.silu_vtcm);
  const V mu0 = ((const HVX_UVector *)g_km_map.gn_mu)[0];
  const V sc0 = ((const HVX_UVector *)g_km_map.gn_sc)[0];
  const V bi0 = ((const HVX_UVector *)g_km_map.gn_bi)[0];
  if (C <= 32) {
    for (int i = v0; i < v1; i++) {
      V y = maddf(subf(x[i], mu0), sc0, bi0);
      x[i] = subf(POSITIVE_V(y), eval_curve(ABS_V(y), &cv));
    }
  } else {
    const V mu1 = ((const HVX_UVector *)g_km_map.gn_mu)[1];
    const V sc1 = ((const HVX_UVector *)g_km_map.gn_sc)[1];
    const V bi1 = ((const HVX_UVector *)g_km_map.gn_bi)[1];
    for (int i = v0; i < v1; i += 2) {
      V y0 = maddf(subf(x[i], mu0), sc0, bi0);
      V y1 = maddf(subf(x[i + 1], mu1), sc1, bi1);
      x[i]     = subf(POSITIVE_V(y0), eval_curve(ABS_V(y0), &cv));
      x[i + 1] = subf(POSITIVE_V(y1), eval_curve(ABS_V(y1), &cv));
    }
  }
}

__attribute__((noinline, target("no-hvx")))
static void km_map_gn_silu_nhwc(DspCtx *ctx, float *buf, const float *gw, const float *gb, int C, int HW, int G) {
  const int nvecs = (C * HW) / 32;
  const int cg = C / G;
  const float inv_g = 1.0f / (float)(cg * HW);
  DspJob j = {0}; j.x = buf; j.tiles = C; j.sites = nvecs;

  ctx->finish(ctx->post(km_map_gn_pass1_worker, &j, 2, 0, 0, 0, -1));
  float ch_sum[64];
  const float *p0 = g_km_map.gn_partials, *p1 = g_km_map.gn_partials + 64;
  if (C == 16) {
    for (int c = 0; c < 16; c++) ch_sum[c] = p0[c] + p0[16 + c] + p1[c] + p1[16 + c];
  } else {
    for (int c = 0; c < C; c++) ch_sum[c] = p0[c] + p1[c];
  }
  for (int g = 0; g < G; g++) {
    float s = 0.0f;
    for (int c = 0; c < cg; c++) s += ch_sum[g * cg + c];
    float mu = s * inv_g;
    for (int c = 0; c < cg; c++) {
      g_km_map.gn_mu[g * cg + c] = mu;
      if (C == 16) g_km_map.gn_mu[16 + g * cg + c] = mu;
    }
  }

  ctx->finish(ctx->post(km_map_gn_pass2_worker, &j, 2, 0, 0, 0, -1));
  if (C == 16) {
    for (int c = 0; c < 16; c++) ch_sum[c] = p0[c] + p0[16 + c] + p1[c] + p1[16 + c];
  } else {
    for (int c = 0; c < C; c++) ch_sum[c] = p0[c] + p1[c];
  }
  for (int g = 0; g < G; g++) {
    float vv = 0.0f;
    for (int c = 0; c < cg; c++) vv += ch_sum[g * cg + c];
    float rsd = 1.0f / ctx->sqrtf_fn(vv * inv_g + 1e-5f);
    for (int c = 0; c < cg; c++) {
      int ch = g * cg + c;
      g_km_map.gn_sc[ch] = rsd * gw[ch];
      g_km_map.gn_bi[ch] = gb[ch];
      if (C == 16) {
        g_km_map.gn_sc[16 + ch] = g_km_map.gn_sc[ch];
        g_km_map.gn_bi[16 + ch] = g_km_map.gn_bi[ch];
      }
    }
  }

  ctx->finish(ctx->post(km_map_gn_pass3_worker, &j, 2, 0, 0, 0, -1));
}

/* 2xHVX NHWC im2col + HMX quantizer for conv1 (pure-HVX register path!), conv2 (C=32), conv3 (C=64) in VTCM */
static void km_map_im2col_quant_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int blk = j->band, slot = blk & 1;
  const int in_c = g_km_map.in_c, H = g_km_map.H, W = g_km_map.W, oW = g_km_map.oW;
  const int K_pad = g_km_map.K_pad, kt = g_km_map.kt;
  const float *in = g_km_map.conv_in;
  const int r0 = half * 16, r1 = r0 + 16;
  const V zero = Q6_V_vzero();

  if (in_c == 16) {
    /* Pure-HVX register im2col + direct HMX quantizer (ZERO patch buffer, ZERO scalar code, ZERO divisions!) */
    const int oy = blk >> 1, ox_base = (blk & 1) << 5;
    const V *row0 = (oy > 0) ? (const V *)(in + (2 * oy - 1) * 128 * 16) : 0;
    const V *row1 = (const V *)(in + (2 * oy) * 128 * 16);
    const V *row2 = (const V *)(in + (2 * oy + 1) * 128 * 16);
    V *eng = g_km_map.engine + slot * 6 * 16;
    V *stp = g_km_map.step + slot * 32;
    const V sign = SIGN, magic = F(MAGIC), absm = Q6_V_vsplat_R(0x7fffffff);
    for (int r = r0; r < r1; r += 2) {
      V ua[6], ub[6];
      V pa = F(1e-12f), pb = F(1e-12f);
      for (int p = 0; p < 2; p++) {
        int ox = ox_base + r + p;
        V l0 = (row0 && ox > 0) ? row0[ox - 1] : zero, m0 = row0 ? row0[ox] : zero;
        V l1 = (ox > 0) ? row1[ox - 1] : zero,         m1 = row1[ox];
        V l2 = (ox > 0) ? row2[ox - 1] : zero,         m2 = row2[ox];
        V a1 = Q6_V_valign_VVR(m1, l1, 64);
        V *u = (p == 0) ? ua : ub;
        u[0] = Q6_V_valign_VVR(m0, l0, 64);
        u[1] = Q6_V_valign_VVR(a1, m0, 64);
        u[2] = m1;
        u[3] = Q6_V_valign_VVR(m2, l2, 64);
        u[4] = Q6_V_valign_VVR(zero, m2, 64);
        u[5] = zero;
        V pm = Q6_Vw_vmax_VwVw(Q6_V_vand_VV(u[0], absm), Q6_V_vand_VV(u[1], absm));
        pm = Q6_Vw_vmax_VwVw(pm, Q6_V_vand_VV(u[2], absm));
        pm = Q6_Vw_vmax_VwVw(pm, Q6_V_vand_VV(u[3], absm));
        pm = Q6_Vw_vmax_VwVw(pm, Q6_V_vand_VV(u[4], absm));
        if (p == 0) pa = Q6_Vw_vmax_VwVw(pa, pm); else pb = Q6_Vw_vmax_VwVw(pb, pm);
      }
      for (int rot = 64; rot >= 4; rot >>= 1) {
        pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vror_VR(pa, rot));
        pb = Q6_Vw_vmax_VwVw(pb, Q6_V_vror_VR(pb, rot));
      }
      stp[r] = mulf(pa, F(1.0f / 32767.0f));
      stp[r + 1] = mulf(pb, F(1.0f / 32767.0f));
      V ia = mulf(reciprocal_vec(pa), F(32767.0f)), ib = mulf(reciprocal_vec(pb), F(32767.0f));
      for (int k = 0; k < 5; k++)
        eng[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(maddf(ub[k], ib, magic), maddf(ua[k], ia, magic)), sign);
      eng[5 * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(magic, magic), sign);
    }
    return;
  }

  float *patch = g_km_map.patch + slot * 32 * K_pad;
  const int oW_mask = oW - 1, oW_shift = (oW == 32) ? 5 : 4;
  const int K_real = in_c * 9;
  for (int r = r0; r < r1; r++) {
    int pos = blk * 32 + r;
    int oy = pos >> oW_shift, ox = pos & oW_mask;
    int iy0 = oy * 2 - 1, ix0 = ox * 2 - 1;
    float *dst = patch + r * K_pad;
    if (oy > 0 && ox > 0 && ix0 + 2 < W && iy0 + 2 < H) {
      if (in_c == 32) {
        for (int ky = 0; ky < 3; ky++) {
          const V *s = (const V *)(in + ((iy0 + ky) * W + ix0) * 32);
          V *d = (V *)(dst + ky * 96);
          d[0] = s[0]; d[1] = s[1]; d[2] = s[2];
        }
        ((V *)dst)[9] = zero;
      } else { /* in_c == 64 */
        for (int ky = 0; ky < 3; ky++) {
          const V *s = (const V *)(in + ((iy0 + ky) * W + ix0) * 64);
          V *d = (V *)(dst + ky * 192);
          d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3]; d[4] = s[4]; d[5] = s[5];
        }
      }
    } else {
      for (int ky = 0; ky < 3; ky++) {
        int iy = iy0 + ky;
        for (int kx = 0; kx < 3; kx++) {
          int ix = ix0 + kx;
          float *d = dst + (ky * 3 + kx) * in_c;
          if ((unsigned)iy < (unsigned)H && (unsigned)ix < (unsigned)W) {
            const float *s = in + (iy * W + ix) * in_c;
            if (in_c == 32) *(HVX_UVector *)d = *(const V *)s;
            else { ((V *)d)[0] = ((const V *)s)[0]; ((V *)d)[1] = ((const V *)s)[1]; }
          } else {
            if (in_c == 32) *(HVX_UVector *)d = zero;
            else { ((V *)d)[0] = zero; ((V *)d)[1] = zero; }
          }
        }
      }
      if (K_real < K_pad) ((V *)dst)[K_real / 32] = zero;
    }
  }
  km_quant_rows_pad(patch, K_pad, K_pad, K_pad, g_km_map.engine + slot * kt * 16, g_km_map.step + slot * 32, r0, r1);
}

static void km_map_hmx_unpack_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int blk = j->band, tslot = blk & 1;
  const int nt = g_km_map.nt, out_c = g_km_map.out_c;
  const uint8_t *tbase = g_km_map.tiles + tslot * 2 * 6144;
  const uint8_t *wd = g_km_map.wd_vtcm;
  const V *step = g_km_map.step + tslot * 32;
  float *out = g_km_map.conv_out + blk * 32 * out_c;
  const int r0 = half * 16, r1 = r0 + 16;
  for (int n = 0; n < nt; n++) {
    const uint8_t *tw = wd + n * 1024, *set = tbase + n * 6144;
    for (int r = r0; r < r1; r++)
      ((V *)(out + r * out_c))[n] = hmx_f32_unpack_row(set, tw, step[r], r, 2);
  }
}

__attribute__((noinline, target("no-hvx")))
static void km_map_conv_hmx(DspCtx *ctx, const float *in_nhwc, float *out_nhwc, const uint8_t *w_ddr,
                            int in_c, int out_c, int H, int W) {
  const int oH = H / 2, oW = W / 2, nblk = (oH * oW) / 32;
  const int K_pad = (in_c * 9 + 63) & ~63;
  const int kt = K_pad / 32, nt = out_c / 32;
  const int plane = kt * 1024;
  const int w_bytes = nt * (2 * plane + 1024);
  dma_to_vtcm(w_ddr, g_km_map.w_vtcm, (uint32_t)w_bytes);
  g_km_map.wd_vtcm = g_km_map.w_vtcm + nt * 2 * plane;
  g_km_map.in_c = in_c; g_km_map.out_c = out_c; g_km_map.H = H; g_km_map.W = W;
  g_km_map.oH = oH; g_km_map.oW = oW; g_km_map.K_pad = K_pad; g_km_map.kt = kt; g_km_map.nt = nt;
  g_km_map.conv_in = in_nhwc; g_km_map.conv_out = out_nhwc;

  int prep_gid[2] = {-1, -1}, unp_gid[2] = {-1, -1};
  DspJob j0 = {0}; j0.band = 0;
  prep_gid[0] = ctx->post(km_map_im2col_quant_worker, &j0, 2, 0, 0, 0, -1);

  for (int blk = 0; blk < nblk; blk++) {
    const int s = blk & 1;
    ctx->finish(prep_gid[s]);
    if (blk + 1 < nblk) {
      /* Wait for previous unpack on slot s^1 before overwriting step[s^1] & engine[s^1] */
      DspJob jn = {0}; jn.band = blk + 1;
      prep_gid[s ^ 1] = ctx->post(km_map_im2col_quant_worker, &jn, 2, 0, 0, 0, unp_gid[s ^ 1]);
    }
    if (unp_gid[s] >= 0) ctx->finish(unp_gid[s]);
    for (int n = 0; n < nt; n++)
      hmx_sums16(g_km_map.engine + s * kt * 16, g_km_map.w_vtcm + n * 2 * plane,
                 g_km_map.tiles + (s * 2 + n) * 6144, g_km_map.wd_vtcm + n * 1024, (unsigned)kt * 2048u - 1u, plane);
    __asm__ volatile("{ syncht }" ::: "memory");
    DspJob ju = {0}; ju.band = blk;
    unp_gid[s] = ctx->post(km_map_hmx_unpack_worker, &ju, 2, 0, 0, 0, -1);
  }
  if (unp_gid[0] >= 0) ctx->finish(unp_gid[0]);
  if (unp_gid[1] >= 0) ctx->finish(unp_gid[1]);
}

/* AvgPool4 on [16, 16, 64] NHWC in VTCM b1 -> [64, 4, 4] CHW in out_1024 */
static void km_map_avgpool_worker(const DspJob *j, int worker, int cell) {
  (void)j; (void)worker;
  const int py = cell >> 2, px = cell & 3;
  const float *b1 = g_km_map.b1;
  V s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
  for (int dy = 0; dy < 4; dy++) {
    for (int dx = 0; dx < 4; dx++) {
      const V *p = (const V *)(b1 + ((py * 4 + dy) * 16 + (px * 4 + dx)) * 64);
      s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, p[0]);
      s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, p[1]);
    }
  }
  float tmp[64] __attribute__((aligned(128)));
  ((V *)tmp)[0] = mulf(SF(s0), F(1.0f / 16.0f));
  ((V *)tmp)[1] = mulf(SF(s1), F(1.0f / 16.0f));
  float *out = g_km_map.out_1024;
  for (int c = 0; c < 64; c++) out[c * 16 + cell] = tmp[c];
}

__attribute__((noinline, target("no-hvx")))
static void km_map_encoder_run(DspCtx *ctx, float *state, const float *nav_map,
                               const float *w0, const uint8_t *w1_hmx, const uint8_t *w2_hmx, const uint8_t *w3_hmx,
                               const float *gn_params, const V *silu_curve, const float *zero_out, float *out_1024) {
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  g_km_map.state = state; g_km_map.nav_map = nav_map; g_km_map.out_1024 = out_1024;
  g_km_map.w0 = w0; g_km_map.gn = gn_params; g_km_map.zero_out = zero_out;

  DspJob jc = {0}; jc.n = hdr[2];
  ctx->finish(ctx->post(km_map_check_worker, &jc, 2, 0, 0, 0, -1));
  if ((g_km_map.nz_flag[0] | g_km_map.nz_flag[1]) == 0) {
    DspJob jcp = {0}; jcp.n = 0; jcp.p = zero_out;
    ctx->finish(ctx->post(km_map_copy_worker, &jcp, 1, 0, 0, 0, -1));
    return;
  }
  if (hdr[2] && (g_km_map.diff_flag[0] | g_km_map.diff_flag[1]) == 0) {
    DspJob jcp = {0}; jcp.n = 0; jcp.p = state + KM_OFF_LAST_MOUT;
    ctx->finish(ctx->post(km_map_copy_worker, &jcp, 1, 0, 0, 0, -1));
    return;
  }

  /* 100% VTCM workspace (1926 KiB / 2048 KiB) */
  uint8_t *const vtcm = ctx->vtcm;
  g_km_map.b0          = (float *)(vtcm + 0);            /* 1024 KiB */
  g_km_map.b1          = (float *)(vtcm + 1024 * 1024);  /*  512 KiB */
  g_km_map.w_vtcm      = vtcm + 1536 * 1024;             /*   96 KiB */
  g_km_map.engine      = (V *)(vtcm + 1632 * 1024);      /*   72 KiB */
  g_km_map.step        = (V *)(vtcm + 1712 * 1024);      /*    8 KiB */
  g_km_map.patch       = (float *)(vtcm + 1728 * 1024);  /*  144 KiB */
  g_km_map.tiles       = vtcm + 1888 * 1024;             /*   24 KiB */
  g_km_map.silu_vtcm   = (V *)(vtcm + 1920 * 1024);      /*  512 B */
  g_km_map.gn_partials = (float *)(vtcm + 1922 * 1024);  /*  512 B */
  dma_to_vtcm(silu_curve, g_km_map.silu_vtcm, 512);

  DspJob j0 = {0};
  ctx->finish(ctx->post(km_map_conv0_worker, &j0, 2, 0, 0, 0, -1));
  km_map_gn_silu_nhwc(ctx, g_km_map.b0, gn_params + 0,   gn_params + 16,  16, 128 * 128, 4);
  km_map_conv_hmx(ctx, g_km_map.b0, g_km_map.b1, w1_hmx, 16, 32, 128, 128);
  km_map_gn_silu_nhwc(ctx, g_km_map.b1, gn_params + 32,  gn_params + 64,  32, 64 * 64,   8);
  km_map_conv_hmx(ctx, g_km_map.b1, g_km_map.b0, w2_hmx, 32, 64, 64,  64);
  km_map_gn_silu_nhwc(ctx, g_km_map.b0, gn_params + 96,  gn_params + 160, 64, 32 * 32,   8);
  km_map_conv_hmx(ctx, g_km_map.b0, g_km_map.b1, w3_hmx, 64, 64, 32,  32);
  km_map_gn_silu_nhwc(ctx, g_km_map.b1, gn_params + 224, gn_params + 288, 64, 16 * 16,   8);

  DspJob jp = {0};
  ctx->finish(ctx->post(km_map_avgpool_worker, &jp, 16, 0, 0, 0, -1));

  DspJob jsv = {0}; jsv.n = 1;
  ctx->finish(ctx->post(km_map_copy_worker, &jsv, 2, 0, 0, 0, -1));
  hdr[2] = 1;
}
"""

# ***** 4. 2xHVX Norms, State & Fused Glue Kernels (eliminates ALL 83 tinygrad E_/r_ kernels!) *****
KM_GLUE_C = KM_COMMON_C + r"""
static void km_ln_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int rows = j->sites, dim = j->tiles, nv = dim / 32;
  const int r0 = (rows == 1) ? 0 : (half * rows / 2);
  const int r1 = (rows == 1) ? 1 : ((half + 1) * rows / 2);
  const float *x = (const float *)j->x, *w = (const float *)j->p, *b = (const float *)j->q;
  float *y = (float *)j->z;
  const V inv_d = F(1.0f / (float)dim), eps = F(1e-5f);
  const V *wv = (const V *)w, *bv = (const V *)b;
  for (int r = r0; r < r1; r++) {
    const V *xr = (const V *)(x + r * dim);
    V *yr = (V *)(y + r * dim);
    V s = Q6_V_vzero();
    for (int i = 0; i < nv; i++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, xr[i]);
    V mu = mulf(km_hsum_vec(SF(s)), inv_d);
    V vv = Q6_V_vzero();
    for (int i = 0; i < nv; i++) {
      V d = subf(xr[i], mu);
      vv = Q6_Vqf32_vadd_Vqf32Vqf32(vv, Q6_Vqf32_vmpy_VsfVsf(d, d));
    }
    V rsd = roots_vec(maddf(km_hsum_vec(SF(vv)), inv_d, eps));
    for (int i = 0; i < nv; i++) yr[i] = maddf(mulf(subf(xr[i], mu), rsd), wv[i], bv[i]);
  }
}

static void km_rms_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int rows = j->sites, dim = j->tiles, nv = dim / 32;
  const int r0 = (rows == 1) ? 0 : (half * rows / 2);
  const int r1 = (rows == 1) ? 1 : ((half + 1) * rows / 2);
  const float *x = (const float *)j->x, *w = (const float *)j->p;
  float *y = (float *)j->z;
  const V inv_d = F(1.0f / (float)dim), eps = F(1e-5f);
  const V *wv = (const V *)w;
  for (int r = r0; r < r1; r++) {
    const V *xr = (const V *)(x + r * dim);
    V *yr = (V *)(y + r * dim);
    V vv = Q6_V_vzero();
    for (int i = 0; i < nv; i++) vv = Q6_Vqf32_vadd_Vqf32Vqf32(vv, Q6_Vqf32_vmpy_VsfVsf(xr[i], xr[i]));
    V rsd = roots_vec(maddf(km_hsum_vec(SF(vv)), inv_d, eps));
    for (int i = 0; i < nv; i++) yr[i] = mulf(mulf(xr[i], rsd), wv[i]);
  }
}

static void km_mean_cols_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int rows = j->sites, nv = j->tiles;
  const int v0 = half * (nv / 2), v1 = v0 + (nv / 2);
  const V *x = (const V *)j->x;
  V *out = (V *)j->z;
  const V inv_r = F(1.0f / (float)rows);
  for (int v = v0; v < v1; v++) {
    V s = Q6_V_vzero();
    for (int r = 0; r < rows; r++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, x[r * nv + v]);
    out[v] = mulf(SF(s), inv_r);
  }
}

static void km_se_sig_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int v0 = half * 16, v1 = v0 + 16;
  const V *in = (const V *)j->x; V *out = (V *)j->z;
  for (int v = v0; v < v1; v++) out[v] = km_sigmoid_v(in[v]);
}

static void km_se_mul_gelu_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int r0 = half * 16, r1 = r0 + 16;
  const V *fc = (const V *)j->x, *sg = (const V *)j->p;
  V *out = (V *)j->z;
  const Curve cv = curve_of((const V *)j->q);
  for (int r = r0; r < r1; r++) {
    const V *fr = fc + r * 32; V *or_ = out + r * 32;
    for (int v = 0; v < 32; v++) {
      V y = mulf(fr[v], sg[v]);
      or_[v] = subf(POSITIVE_V(y), eval_curve(ABS_V(y), &cv));
    }
  }
}

static void km_rect_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int nv = j->sites;
  const int v0 = (nv <= 4) ? 0 : (half * nv / 2);
  const int v1 = (nv <= 4) ? nv : ((half + 1) * nv / 2);
  const V *src = (const V *)j->x; V *dst = (V *)j->z;
  const Curve cv = curve_of((const V *)j->p);
  for (int i = v0; i < v1; i++) dst[i] = subf(POSITIVE_V(src[i]), eval_curve(ABS_V(src[i]), &cv));
}

static void km_state_reset_worker(const DspJob *j, int worker, int i) {
  (void)worker; (void)i;
  float *state = (float *)j->x;
  km_zero_v(state, 1315552 / 32);
  uint8_t *kwd = (uint8_t *)(state + KM_OFF_K_WD);
  for (int k = 0; k < 4 * 8 * 8; k++) {
    int32_t *w0 = (int32_t *)(kwd + k * 1024), *w1 = w0 + 64, *w2 = w0 + 128;
    float *sc = (float *)(w0 + 192), *bi = (float *)(w0 + 224);
    for (int c = 0; c < 32; c++) {
      w0[c] = 7 << 10; w0[32 + c] = 1 << 24;
      w1[c] = 16 << 10; w1[32 + c] = 0;
      w2[c] = 11 << 10; w2[32 + c] = 1 << 20;
      sc[c] = 1e-12f; bi[c] = 0.0f;
    }
  }
  uint8_t *pkwd = (uint8_t *)(state + KM_OFF_PDH_K_WD);
  for (int k = 0; k < 4 * 9; k++) {
    int32_t *w0 = (int32_t *)(pkwd + k * 1024), *w1 = w0 + 64, *w2 = w0 + 128;
    float *sc = (float *)(w0 + 192), *bi = (float *)(w0 + 224);
    for (int c = 0; c < 32; c++) {
      w0[c] = 7 << 10; w0[32 + c] = 1 << 24;
      w1[c] = 16 << 10; w1[32 + c] = 0;
      w2[c] = 11 << 10; w2[32 + c] = 1 << 20;
      sc[c] = 1e-12f; bi[c] = 0.0f;
    }
  }
}

static struct {
  float *state, *hist_feat, *d_both, *mn_both, *tpos_k, *traffic_out, *action_t_out;
  const float *feat, *map_feat, *nav_feat, *controls, *tpos_hist;
  const int32_t *desire_idx;
} g_km_st;

static void km_state_step_worker(const DspJob *j, int worker, int task) {
  (void)j; (void)worker;
  float *state = g_km_st.state;
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  int slot = hdr[0], fq_head = hdr[1];
  int phys = (fq_head + 2 + 4 * slot) & 31;
  float *fq = state + KM_OFF_FEAT;
  if (task == 0) {
    km_copy_v(g_km_st.hist_feat, fq + phys * 16384, 512);
    km_copy_v(fq + fq_head * 16384, g_km_st.feat, 512);
  } else {
    float *mq = state + KM_OFF_MN;
    km_copy_v(g_km_st.mn_both, mq + phys * 128, 4);
    km_copy_v(g_km_st.mn_both + 128, g_km_st.map_feat, 2);
    km_copy_v(g_km_st.mn_both + 192, g_km_st.nav_feat, 2);
    km_copy_v(mq + fq_head * 128, g_km_st.mn_both + 128, 4);
    km_copy_v(g_km_st.tpos_k, g_km_st.tpos_hist + slot * 512, 16);
    g_km_st.traffic_out[0] = g_km_st.controls[8]; g_km_st.traffic_out[1] = g_km_st.controls[9];
    g_km_st.action_t_out[0] = g_km_st.controls[10]; g_km_st.action_t_out[1] = g_km_st.controls[11];

    float *dq = state + KM_OFF_DESIRE;
    for (int i = 0; i < 131 * 8; i++) dq[i] = dq[i + 8];
    for (int k = 0; k < 8; k++) dq[131 * 8 + k] = g_km_st.controls[k];
    float d33[33 * 8];
    for (int g = 0; g < 33; g++) {
      for (int k = 0; k < 8; k++) {
        float m = dq[(g * 4 + 0) * 8 + k];
        for (int u = 1; u < 4; u++) { float v = dq[(g * 4 + u) * 8 + k]; if (v > m) m = v; }
        d33[g * 8 + k] = m;
      }
    }
    const int32_t *didx = g_km_st.desire_idx;
    float *dk = g_km_st.d_both, *dl = g_km_st.d_both + 200;
    for (int p = 0; p < 25; p++) {
      int ik = didx[slot * 25 + p], il = didx[8 * 25 + p];
      for (int k = 0; k < 8; k++) { dk[p * 8 + k] = d33[ik * 8 + k]; dl[p * 8 + k] = d33[il * 8 + k]; }
    }
    hdr[1] = (fq_head + 1) & 31;
  }
}

static struct {
  const float *hist_feat, *feat, *tpos_k, *tpos_live, *spos, *tr, *at, *d_emb, *mn_emb;
  float *x_out;
} g_km_tok;

static void km_tok_build_worker(const DspJob *j, int worker, int half) {
  (void)j; (void)worker;
  const V *base_f = (const V *)(half == 0 ? g_km_tok.hist_feat : g_km_tok.feat);
  const V *tpos   = (const V *)(half == 0 ? g_km_tok.tpos_k : g_km_tok.tpos_live);
  const V *d_e    = (const V *)(g_km_tok.d_emb + half * 512);
  const V *mn_e   = (const V *)(g_km_tok.mn_emb + half * 512);
  const V *tr     = (const V *)g_km_tok.tr, *at = (const V *)g_km_tok.at, *spos = (const V *)g_km_tok.spos;
  V *out = (V *)(g_km_tok.x_out + half * 32 * 512);
  V add_v[16];
  for (int v = 0; v < 16; v++) add_v[v] = addf(addf(tpos[v], d_e[v]), addf(addf(tr[v], at[v]), mn_e[v]));
  for (int t = 0; t < 32; t++) {
    for (int v = 0; v < 16; v++) out[t * 16 + v] = addf(addf(base_f[t * 16 + v], spos[t * 16 + v]), add_v[v]);
  }
}

static void km_copy_last_worker(const DspJob *j, int worker, int i) {
  (void)worker; (void)i;
  km_copy_v(j->z, (const float *)j->x + 63 * 512, 16);
}

static struct {
  const float *plan_init, *mean495, *inv_std495, *mask495, *freqs, *expand1;
  float *p0_out, *feat_out;
} g_km_pe;

static void km_pdh_embed_worker(const DspJob *j, int worker, int half) {
  (void)j; (void)worker;
  if (half == 0) {
    /* First compute p0[0..495] */
    const float *pi = g_km_pe.plan_init, *mn = g_km_pe.mean495, *is = g_km_pe.inv_std495;
    float *p0 = g_km_pe.p0_out;
    for (int i = 0; i < 495; i++) p0[i] = (pi[i] - mn[i]) * is[i];
  }
}

static void km_pdh_embed_rows_worker(const DspJob *j, int worker, int half) {
  (void)j; (void)worker;
  const int r0 = half == 0 ? 0 : 17, r1 = half == 0 ? 17 : 33;
  const float *p0 = g_km_pe.p0_out, *mk = g_km_pe.mask495, *fr = g_km_pe.freqs, *ex = g_km_pe.expand1;
  for (int r = r0; r < r1; r++) {
    float *dst = g_km_pe.feat_out + r * 383;
    float ang[128] __attribute__((aligned(128)));
    for (int c = 0; c < 15; c++) {
      float v = p0[r * 15 + c] * mk[r * 15 + c];
      dst[c] = v;
      for (int f = 0; f < 8; f++) ang[c * 8 + f] = v * fr[f];
    }
    for (int k = 120; k < 128; k++) ang[k] = 0.0f;
    float sn[128] __attribute__((aligned(128))), cs[128] __attribute__((aligned(128)));
    for (int v = 0; v < 4; v++) km_sincos_v(((const V *)ang)[v], &((V *)sn)[v], &((V *)cs)[v]);
    for (int k = 0; k < 120; k++) { dst[15 + k] = sn[k]; dst[135 + k] = cs[k]; }
    const float *er = ex + r * 128;
    for (int k = 0; k < 128; k++) dst[255 + k] = er[k];
  }
}

static void km_swiglu_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int r0 = half == 0 ? 0 : 17, r1 = half == 0 ? 17 : 33;
  const float *pfc = (const float *)j->x;
  float *out = (float *)j->z;
  const Curve cv = curve_of((const V *)j->p);
  for (int r = r0; r < r1; r++) {
    const V *a = (const V *)(pfc + r * 1536);
    const V *b = (const V *)(pfc + r * 1536 + 768);
    V *o = (V *)(out + r * 768);
    for (int v = 0; v < 24; v++) {
      V g = subf(POSITIVE_V(a[v]), eval_curve(ABS_V(a[v]), &cv));
      o[v] = mulf(g, b[v]);
    }
  }
}

static struct {
  const float *p0, *delta, *mask495, *std495, *mean495, *pa_nw, *pa_nb;
  float *plan_495, *pa_ln;
} g_km_pf;

static void km_pdh_finish_worker(const DspJob *j, int worker, int i) {
  (void)j; (void)worker; (void)i;
  float pn[495];
  double sum = 0.0;
  const float *p0 = g_km_pf.p0, *dl = g_km_pf.delta, *mk = g_km_pf.mask495;
  const float *sd = g_km_pf.std495, *mn = g_km_pf.mean495;
  float *p495 = g_km_pf.plan_495;
  for (int r = 0; r < 33; r++) {
    for (int c = 0; c < 15; c++) {
      int idx = r * 15 + c;
      float v = (p0[idx] + dl[r * 15 + c]) * mk[idx];
      pn[idx] = v;
      p495[idx] = v * sd[idx] + mn[idx];
      sum += (double)v;
    }
  }
  float mu = (float)(sum / 495.0);
  double vv = 0.0;
  for (int k = 0; k < 495; k++) { float d = pn[k] - mu; vv += (double)(d * d); }
  float rsd = 1.0f / ((DspCtx *)j->p)->sqrtf_fn((float)(vv / 495.0) + 1e-5f);
  const float *nw = g_km_pf.pa_nw, *nb = g_km_pf.pa_nb;
  float *out = g_km_pf.pa_ln;
  for (int k = 0; k < 495; k++) out[k] = (pn[k] - mu) * rsd * nw[k] + nb[k];
}

static struct {
  const float *pp, *pose, *plan_495, *lead, *lead_prob, *desire_st, *action, *map_feat, *nav_feat;
  float *state, *out;
} g_km_pk;

static void km_pack_out_worker(const DspJob *j, int worker, int i) {
  (void)j; (void)worker; (void)i;
  float *o = g_km_pk.out;
  int at = 0;
  for (int k = 0; k < 887; k++) o[at++] = g_km_pk.pp[k];
  for (int k = 0; k < 12; k++)  o[at++] = g_km_pk.pose[k];
  for (int k = 0; k < 18; k++)  o[at++] = g_km_pk.pp[887 + k];
  for (int k = 0; k < 495; k++) o[at++] = g_km_pk.plan_495[k];
  for (int k = 0; k < 495; k++) o[at++] = 0.0f;
  for (int k = 0; k < 144; k++) o[at++] = g_km_pk.lead[k];
  for (int k = 0; k < 3; k++)   o[at++] = g_km_pk.lead_prob[k];
  for (int k = 0; k < 8; k++)   o[at++] = g_km_pk.desire_st[k];
  for (int k = 0; k < 4; k++)   o[at++] = g_km_pk.action[k];
  for (int k = 0; k < 64; k++)  o[at++] = g_km_pk.map_feat[k];
  for (int k = 0; k < 64; k++)  o[at++] = g_km_pk.nav_feat[k];
  o[at++] = 0.0f; o[at++] = 0.0f;
  int32_t *hdr = (int32_t *)(g_km_pk.state + KM_OFF_HDR);
  hdr[0] = (hdr[0] + 1) & 7;
}
"""


# ***** Python Custom-Kernel Wrappers (ALL multi_hvx=True!) *****

def km_hmx_linear(x: Tensor, w_chunks: Tensor, w_sizes: Tensor, rows: int, in_f: int, pad_in: int,
                  out_f: int, pad_out: int, bits: int = 16, act: int = 0, curve: Tensor | None = None,
                  add_src: Tensor | None = None, scale_vec: Tensor | None = None, add_mode: int = 0) -> Tensor:
  planes = 2 if bits == 16 else 1
  n_chunks = int(w_sizes.shape[0])
  has_scale = 1 if scale_vec is not None else 0
  cv = curve if curve is not None else x
  ad = add_src if add_src is not None else x
  sc = scale_vec if scale_vec is not None else x
  out = Tensor.empty(rows, out_f, dtype=dtypes.float, device=x.device) if x.ndim == 2 else Tensor.empty(out_f, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"km_lin_{rows}x{in_f}x{out_f}_b{bits}_a{act}_d{add_mode}_s{has_scale}",
    toplevel=KM_LIN_C,
    multi_hvx=True,
    body=f"km_hmx_linear_run(dsp_ctx, (const float *)$1, (float *)$0, (const uint8_t *)$2, (const uint32_t *)$3, "
         f"(const V *)$4, (const float *)$5, (const float *)$6, "
         f"{n_chunks}, {rows}, {in_f}, {pad_in}, {out_f}, {pad_out}, {planes}, {act}, {add_mode}, {has_scale});",
  )
  return Tensor.custom_kernel(out, x, w_chunks, w_sizes, cv, ad, sc, fxn=fxn)[0]


def km_layernorm(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
  dim = int(x.shape[-1])
  rows = int(x.numel()) // dim
  assert dim % 32 == 0
  njobs = 1 if rows == 1 else 2
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"km_ln_{rows}x{dim}",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body=f"DspJob j={{0}}; j.x=(void *)$1; j.p=$2; j.q=$3; j.z=$0; j.sites={rows}; j.tiles={dim}; "
         f"dsp_ctx->finish(dsp_ctx->post(km_ln_worker, &j, {njobs}, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, x, w, b, fxn=fxn)[0]


def km_rmsnorm(x: Tensor, w: Tensor) -> Tensor:
  dim = int(x.shape[-1])
  rows = int(x.numel()) // dim
  assert dim % 32 == 0
  njobs = 1 if rows == 1 else 2
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"km_rms_{rows}x{dim}",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body=f"DspJob j={{0}}; j.x=(void *)$1; j.p=$2; j.z=$0; j.sites={rows}; j.tiles={dim}; "
         f"dsp_ctx->finish(dsp_ctx->post(km_rms_worker, &j, {njobs}, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, x, w, fxn=fxn)[0]


def km_rectify(x: Tensor, curve: Tensor, name: str = "km_rect") -> Tensor:
  n = int(x.numel())
  assert n % 32 == 0
  nv = n // 32
  njobs = 1 if nv <= 4 else 2
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"{name}_{n}",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body=f"DspJob j={{0}}; j.x=(void *)$1; j.p=$2; j.z=$0; j.sites={nv}; "
         f"dsp_ctx->finish(dsp_ctx->post(km_rect_worker, &j, {njobs}, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, x, curve, fxn=fxn)[0]


def km_mean_cols(x: Tensor) -> Tensor:
  rows, cols = int(x.shape[0]), int(x.shape[1])
  assert cols % 64 == 0
  out = Tensor.empty(cols, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    f"km_mean_{rows}x{cols}",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body=f"DspJob j={{0}}; j.x=(void *)$1; j.z=$0; j.sites={rows}; j.tiles={cols // 32}; "
         f"dsp_ctx->finish(dsp_ctx->post(km_mean_cols_worker, &j, 2, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, x, fxn=fxn)[0]


def km_se_mul_gelu(fc32: Tensor, se_logits: Tensor, gelu_curve: Tensor) -> Tensor:
  out = Tensor.empty(32, 1024, dtype=dtypes.float, device=fc32.device)
  fxn = dsp_kernel(
    "km_se_mul_gelu",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="void *sg = dsp_ctx->vtcm; "
         "DspJob j1={0}; j1.x=(void *)$2; j1.z=sg; dsp_ctx->finish(dsp_ctx->post(km_se_sig_worker, &j1, 2, 0, 0, 0, -1)); "
         "DspJob j2={0}; j2.x=(void *)$1; j2.p=sg; j2.q=$3; j2.z=$0; dsp_ctx->finish(dsp_ctx->post(km_se_mul_gelu_worker, &j2, 2, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, fc32, se_logits, gelu_curve, fxn=fxn)[0]


def km_state_reset(state: Tensor) -> Tensor:
  fxn = dsp_kernel(
    "km_state_reset",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="DspJob j={0}; j.x=$0; dsp_ctx->finish(dsp_ctx->post(km_state_reset_worker, &j, 1, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(state, fxn=fxn)[0]


def km_state_step(state: Tensor, feat: Tensor, map_feat: Tensor, nav_feat: Tensor, controls: Tensor,
                  desire_idx: Tensor, tpos_hist: Tensor) -> tuple[Tensor, ...]:
  dev = state.device
  hist_feat = Tensor.empty(32, 512, dtype=dtypes.float, device=dev)
  d_both = Tensor.empty(2, 200, dtype=dtypes.float, device=dev)
  mn_both = Tensor.empty(2, 128, dtype=dtypes.float, device=dev)
  tpos_k = Tensor.empty(512, dtype=dtypes.float, device=dev)
  traffic = Tensor.empty(2, dtype=dtypes.float, device=dev)
  action_t = Tensor.empty(2, dtype=dtypes.float, device=dev)
  fxn = dsp_kernel(
    "km_state_step",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="g_km_st.state=(float *)$0; g_km_st.hist_feat=(float *)$1; g_km_st.d_both=(float *)$2; "
         "g_km_st.mn_both=(float *)$3; g_km_st.tpos_k=(float *)$4; g_km_st.traffic_out=(float *)$5; g_km_st.action_t_out=(float *)$6; "
         "g_km_st.feat=(const float *)$7; g_km_st.map_feat=(const float *)$8; g_km_st.nav_feat=(const float *)$9; "
         "g_km_st.controls=(const float *)$10; g_km_st.desire_idx=(const int32_t *)$11; g_km_st.tpos_hist=(const float *)$12; "
         "DspJob j={0}; dsp_ctx->finish(dsp_ctx->post(km_state_step_worker, &j, 2, 0, 0, 0, -1));",
  )
  res = Tensor.custom_kernel(state, hist_feat, d_both, mn_both, tpos_k, traffic, action_t,
                             feat, map_feat, nav_feat, controls, desire_idx, tpos_hist, fxn=fxn)
  return res[:7]


def km_tok_build(hist_feat: Tensor, feat: Tensor, tpos_k: Tensor, tpos_live: Tensor, spos: Tensor,
                 tr: Tensor, at: Tensor, d_emb: Tensor, mn_emb: Tensor) -> Tensor:
  out = Tensor.empty(64, 512, dtype=dtypes.float, device=feat.device)
  fxn = dsp_kernel(
    "km_tok_build",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="g_km_tok.x_out=(float *)$0; g_km_tok.hist_feat=(const float *)$1; g_km_tok.feat=(const float *)$2; "
         "g_km_tok.tpos_k=(const float *)$3; g_km_tok.tpos_live=(const float *)$4; g_km_tok.spos=(const float *)$5; "
         "g_km_tok.tr=(const float *)$6; g_km_tok.at=(const float *)$7; g_km_tok.d_emb=(const float *)$8; g_km_tok.mn_emb=(const float *)$9; "
         "DspJob j={0}; dsp_ctx->finish(dsp_ctx->post(km_tok_build_worker, &j, 2, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, hist_feat, feat, tpos_k, tpos_live, spos, tr, at, d_emb, mn_emb, fxn=fxn)[0]


def km_extract_last(x: Tensor) -> Tensor:
  out = Tensor.empty(512, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(
    "km_extract_last",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="DspJob j={0}; j.x=(void *)$1; j.z=$0; dsp_ctx->finish(dsp_ctx->post(km_copy_last_worker, &j, 1, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, x, fxn=fxn)[0]


def km_ts_attn_qkv(state: Tensor, qkv: Tensor, qn_w: Tensor, qn_b: Tensor, kn_w: Tensor, kn_b: Tensor,
                   act_bias: Tensor, layer: int) -> tuple[Tensor, Tensor]:
  out = Tensor.empty(64, 512, dtype=dtypes.float, device=state.device)
  fxn = dsp_kernel(
    f"km_ts_attn_l{layer}",
    toplevel=KM_ATTN_C,
    multi_hvx=True,
    body=f"km_ts_attn_qkv_run(dsp_ctx, (float *)$1, (const float *)$2, (const float *)$3, (const float *)$4, "
         f"(const float *)$5, (const float *)$6, (const float *)$7, (float *)$0, {layer});",
  )
  o_t, st_t = Tensor.custom_kernel(out, state, qkv, qn_w, qn_b, kn_w, kn_b, act_bias, fxn=fxn)[:2]
  return o_t, st_t


def km_pdh_ctx_update_kv(state: Tensor, ctx_kv: Tensor, ctx_knorm: Tensor) -> Tensor:
  fxn = dsp_kernel(
    "km_pdh_ctx_update",
    toplevel=KM_ATTN_C,
    multi_hvx=True,
    body="km_pdh_ctx_update_kv_run(dsp_ctx, (float *)$0, (const float *)$1, (const float *)$2);",
  )
  return Tensor.custom_kernel(state, ctx_kv, ctx_knorm, fxn=fxn)[0]


def km_pdh_embed(plan_init: Tensor, mean495: Tensor, inv_std495: Tensor, mask495: Tensor,
                 freqs: Tensor, expand1: Tensor) -> tuple[Tensor, Tensor]:
  dev = plan_init.device
  p0 = Tensor.empty(495, dtype=dtypes.float, device=dev)
  feat_in = Tensor.empty(33, 383, dtype=dtypes.float, device=dev)
  fxn = dsp_kernel(
    "km_pdh_embed",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="g_km_pe.p0_out=(float *)$0; g_km_pe.feat_out=(float *)$1; g_km_pe.plan_init=(const float *)$2; "
         "g_km_pe.mean495=(const float *)$3; g_km_pe.inv_std495=(const float *)$4; g_km_pe.mask495=(const float *)$5; "
         "g_km_pe.freqs=(const float *)$6; g_km_pe.expand1=(const float *)$7; "
         "DspJob j={0}; dsp_ctx->finish(dsp_ctx->post(km_pdh_embed_worker, &j, 1, 0, 0, 0, -1)); "
         "dsp_ctx->finish(dsp_ctx->post(km_pdh_embed_rows_worker, &j, 2, 0, 0, 0, -1));",
  )
  res = Tensor.custom_kernel(p0, feat_in, plan_init, mean495, inv_std495, mask495, freqs, expand1, fxn=fxn)
  return res[0], res[1]


def km_pdh_attn_qkv(state: Tensor, pqkv: Tensor, qn: Tensor, kn: Tensor, layer: int) -> Tensor:
  out = Tensor.empty(33, 256, dtype=dtypes.float, device=pqkv.device)
  fxn = dsp_kernel(
    f"km_pdh_attn_l{layer}",
    toplevel=KM_ATTN_C,
    multi_hvx=True,
    body="km_pdh_attn_qkv_run(dsp_ctx, (const float *)$1, (const float *)$2, (const float *)$3, (const float *)$4, (float *)$0);",
  )
  return Tensor.custom_kernel(out, state, pqkv, qn, kn, fxn=fxn)[0]


def km_swiglu(pfc: Tensor, silu_curve: Tensor) -> Tensor:
  out = Tensor.empty(33, 768, dtype=dtypes.float, device=pfc.device)
  fxn = dsp_kernel(
    "km_swiglu_33x768",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="DspJob j={0}; j.x=(void *)$1; j.p=$2; j.z=$0; dsp_ctx->finish(dsp_ctx->post(km_swiglu_worker, &j, 2, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, pfc, silu_curve, fxn=fxn)[0]


def km_pdh_finish(p0: Tensor, delta: Tensor, mask495: Tensor, std495: Tensor, mean495: Tensor,
                  pa_nw: Tensor, pa_nb: Tensor) -> tuple[Tensor, Tensor]:
  dev = p0.device
  plan_495 = Tensor.empty(495, dtype=dtypes.float, device=dev)
  pa_ln = Tensor.empty(495, dtype=dtypes.float, device=dev)
  fxn = dsp_kernel(
    "km_pdh_finish",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="g_km_pf.plan_495=(float *)$0; g_km_pf.pa_ln=(float *)$1; g_km_pf.p0=(const float *)$2; "
         "g_km_pf.delta=(const float *)$3; g_km_pf.mask495=(const float *)$4; g_km_pf.std495=(const float *)$5; "
         "g_km_pf.mean495=(const float *)$6; g_km_pf.pa_nw=(const float *)$7; g_km_pf.pa_nb=(const float *)$8; "
         "DspJob j={0}; j.p=dsp_ctx; dsp_ctx->finish(dsp_ctx->post(km_pdh_finish_worker, &j, 1, 0, 0, 0, -1));",
  )
  res = Tensor.custom_kernel(plan_495, pa_ln, p0, delta, mask495, std495, mean495, pa_nw, pa_nb, fxn=fxn)
  return res[0], res[1]


def km_pack_out(state: Tensor, pp: Tensor, pose: Tensor, plan_495: Tensor, lead: Tensor, lead_prob: Tensor,
                desire_st: Tensor, action: Tensor, map_feat: Tensor, nav_feat: Tensor) -> Tensor:
  out = Tensor.empty(2196, dtype=dtypes.float, device=state.device)
  fxn = dsp_kernel(
    "km_pack_out",
    toplevel=KM_GLUE_C,
    multi_hvx=True,
    body="g_km_pk.out=(float *)$0; g_km_pk.state=(float *)$1; g_km_pk.pp=(const float *)$2; g_km_pk.pose=(const float *)$3; "
         "g_km_pk.plan_495=(const float *)$4; g_km_pk.lead=(const float *)$5; g_km_pk.lead_prob=(const float *)$6; "
         "g_km_pk.desire_st=(const float *)$7; g_km_pk.action=(const float *)$8; g_km_pk.map_feat=(const float *)$9; "
         "g_km_pk.nav_feat=(const float *)$10; "
         "DspJob j={0}; dsp_ctx->finish(dsp_ctx->post(km_pack_out_worker, &j, 1, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(out, state, pp, pose, plan_495, lead, lead_prob, desire_st, action, map_feat, nav_feat, fxn=fxn)[0]


def km_map_encoder(state: Tensor, nav_map: Tensor, w0: Tensor, w1: Tensor, w2: Tensor, w3: Tensor,
                   gn_params: Tensor, silu_curve: Tensor, zero_out: Tensor) -> tuple[Tensor, Tensor]:
  out = Tensor.empty(1024, dtype=dtypes.float, device=nav_map.device)
  fxn = dsp_kernel(
    "km_map_encoder",
    toplevel=KM_MAP_C,
    multi_hvx=True,
    body="km_map_encoder_run(dsp_ctx, (float *)$1, (const float *)$2, (const float *)$3, "
         "(const uint8_t *)$4, (const uint8_t *)$5, (const uint8_t *)$6, "
         "(const float *)$7, (const V *)$8, (const float *)$9, (float *)$0);",
  )
  o_t, st_t = Tensor.custom_kernel(out, state, nav_map, w0, w1, w2, w3, gn_params, silu_curve, zero_out, fxn=fxn)[:2]
  return o_t, st_t
