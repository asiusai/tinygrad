# Hexagon v68 custom kernels for k-model policy:
# - km_layernorm / km_rmsnorm: fast HVX row normalization
# - km_ts_attn / km_pdh_attn: cached pre-packed HMX K & V tiles (3-op HVX vshuff packer) + HMX Q@K^T + HVX softmax + HMX P@V
# - km_map_encoder: pure HVX conv0/conv1/conv2 + HMX conv3 + GroupNorm + SiLU + AvgPool4 (zero-map fast path)
# - km_state_*: O(1) ring-buffer state (desire_q, feat_q, map_nav_q, pre-packed HMX K & V caches for TS & PDH)
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.primitives import HMX_F32_C

# Persistent state layout (in float32 elements, all 128-byte aligned):
#   header:    32 f32 (hdr[0]=slot 0..7, hdr[1]=fq_head 0..31)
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
#   last_map:  65536 f32 (bit-exact nav_map cache; hdr[2]=valid)
#   last_mout: 1024 f32
KMODEL_STATE_FLOATS = 32 + 1088 + 524288 + 4096 + 262144 + 65536 + 262144 + 40960 + 36864 + 9216 + 36864 + 5760 + 65536 + 1024  # 1,315,552 f32 (5.02 MiB)

KMODEL_OPS_C = HMX_F32_C + r"""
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
static inline void km_copy_u32(void *dst, const void *src, int n_words) {
  uint32_t *d = (uint32_t *)dst; const uint32_t *s = (const uint32_t *)src;
  for (int i = 0; i < n_words; i++) d[i] = s[i];
}
static inline void km_zero_v(void *dst, int n_vecs) {
  V *d = (V *)dst; const V z = Q6_V_vzero();
  for (int i = 0; i < n_vecs; i++) d[i] = z;
}

static inline float km_hsum_v(V x) {
  x = addf(x, Q6_V_vror_VR(x, 64));
  x = addf(x, Q6_V_vror_VR(x, 32));
  x = addf(x, Q6_V_vror_VR(x, 16));
  x = addf(x, Q6_V_vror_VR(x, 8));
  x = addf(x, Q6_V_vror_VR(x, 4));
  float out[32] __attribute__((aligned(128)));
  *(V *)out = x;
  return out[0];
}
static inline float km_hmax_v(V x) {
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 64));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 32));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 16));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 8));
  x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vror_VR(x, 4));
  float out[32] __attribute__((aligned(128)));
  *(V *)out = x;
  return out[0];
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
static inline V km_silu_v(V x) {
  V ax = ABS_V(x);
  V e = km_expf(Q6_V_vxor_VV(ax, Q6_V_vsplat_R(0x80000000)));
  V inv = reciprocal_vec(addf(F(1.0f), e));
  V pos = mulf(x, inv);
  V neg = mulf(mulf(x, e), inv);
  return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vzero(), x), neg, pos);
}

/* ***** Fast HVX LayerNorm & RMSNorm (dim multiple of 32) ***** */
static void km_layernorm_run(const float *x, const float *w, const float *b, float *y, int rows, int dim) {
  const int nv = dim / 32;
  const float inv_d = 1.0f / (float)dim;
  for (int r = 0; r < rows; r++) {
    const V *xr = (const V *)(x + r * dim);
    V *yr = (V *)(y + r * dim);
    V s = Q6_V_vzero();
    for (int i = 0; i < nv; i++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, xr[i]);
    V mu = F(km_hsum_v(SF(s)) * inv_d);
    V v = Q6_V_vzero();
    for (int i = 0; i < nv; i++) {
      V d = subf(xr[i], mu);
      v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_Vqf32_vmpy_VsfVsf(d, d));
    }
    V rsd = roots_vec(F(km_hsum_v(SF(v)) * inv_d + 1e-5f));
    const V *wv = (const V *)w, *bv = (const V *)b;
    for (int i = 0; i < nv; i++) yr[i] = maddf(mulf(subf(xr[i], mu), rsd), wv[i], bv[i]);
  }
}

static void km_rmsnorm_run(const float *x, const float *w, float *y, int rows, int dim) {
  const int nv = dim / 32;
  const float inv_d = 1.0f / (float)dim;
  for (int r = 0; r < rows; r++) {
    const V *xr = (const V *)(x + r * dim);
    V *yr = (V *)(y + r * dim);
    V v = Q6_V_vzero();
    for (int i = 0; i < nv; i++) v = Q6_Vqf32_vadd_Vqf32Vqf32(v, Q6_Vqf32_vmpy_VsfVsf(xr[i], xr[i]));
    V rsd = roots_vec(F(km_hsum_v(SF(v)) * inv_d + 1e-5f));
    const V *wv = (const V *)w;
    for (int i = 0; i < nv; i++) yr[i] = mulf(mulf(xr[i], rsd), wv[i]);
  }
}

/* ***** HMX K & V Tile Packers (zero stack buffers; 100% cache-coherent) ***** */
static inline void km_init_zero_wd(uint8_t *wd) {
  int32_t *w0 = (int32_t *)wd, *w1 = (int32_t *)(wd + 256), *w2 = (int32_t *)(wd + 512);
  float *sc = (float *)(wd + 768), *bi = (float *)(wd + 896);
  for (int c = 0; c < 32; c++) {
    w0[c] = 7 << 10;  w0[32 + c] = 1 << 24;
    w1[c] = 16 << 10; w1[32 + c] = 0;
    w2[c] = 11 << 10; w2[32 + c] = 1 << 20;
    sc[c] = 1e-12f;   bi[c] = 0.0f;
  }
}

static inline void km_pack_32x32_i16_hvx(const int16_t *rows_q, uint8_t *hi_tile, uint8_t *lo_tile,
                                         int32_t *sum_hi, int32_t *sum_lo, uint32_t (*hi_w)[8], uint32_t (*lo_w)[8]) {
  const V half = Q6_Vh_vsplat_R(128);
  const V ones = Q6_Vb_vsplat_R(1);
  for (int r = 0; r < 32; r += 2) {
    V qpair = *(const V *)(rows_q + r * 32);
    V qp128 = Q6_Vh_vadd_VhVh(qpair, half);
    V hi_b = Q6_Vb_vpacko_VhVh(qp128, qp128);
    V lo_b = Q6_Vb_vpacke_VhVh(qpair, qpair);
    uint32_t tmp_h[32] __attribute__((aligned(128))), tmp_l[32] __attribute__((aligned(128)));
    *(V *)tmp_h = hi_b; *(V *)tmp_l = lo_b;
    km_copy_u32(hi_w[r], tmp_h, 16);
    km_copy_u32(lo_w[r], tmp_l, 16);
    V sh = Q6_Vw_vrmpy_VbVb(hi_b, ones);
    V sl = Q6_Vw_vrmpy_VbVb(lo_b, ones);
    int32_t sh_s[32] __attribute__((aligned(128))), sl_s[32] __attribute__((aligned(128)));
    *(V *)sh_s = sh; *(V *)sl_s = sl;
    int s0h = 0, s1h = 0, s0l = 0, s1l = 0;
    for (int k = 0; k < 8; k++) { s0h += sh_s[k]; s1h += sh_s[8 + k]; s0l += sl_s[k]; s1l += sl_s[8 + k]; }
    sum_hi[r] += s0h; sum_hi[r + 1] += s1h;
    sum_lo[r] += s0l; sum_lo[r + 1] += s1l;
  }
  uint32_t *ho = (uint32_t *)hi_tile, *lo = (uint32_t *)lo_tile;
  for (int kg = 0; kg < 8; kg++) {
    uint32_t *hd = ho + kg * 32, *ld = lo + kg * 32;
    for (int c = 0; c < 32; c++) { hd[c] = hi_w[c][kg]; ld[c] = lo_w[c][kg]; }
  }
}

/* Pack 1 K tile (up to 32 rows of 64 f32) -> 4096B w_tile + 1024B wd_tile (scale includes 0.125) */
static void km_pack_k_tile(const float *K_rows, int nrows, uint8_t *w_tile, uint8_t *wd_tile, uint8_t *scratch) {
  const V magic = F(MAGIC), lim = Q6_V_vsplat_R(32639), nlim = Q6_V_vsplat_R(-32639);
  int16_t *q0 = (int16_t *)scratch;
  int16_t *q1 = (int16_t *)(scratch + 2048);
  uint32_t (*hi_w)[8] = (uint32_t (*)[8])(scratch + 4096);
  uint32_t (*lo_w)[8] = (uint32_t (*)[8])(scratch + 5120);
  int32_t sum_hi[32] = {0}, sum_lo[32] = {0};
  float scales[32];
  for (int c = 0; c < 32; c++) {
    if (c < nrows) {
      const float *row = K_rows + c * 64;
      V v0 = ((const HVX_UVector *)row)[0], v1 = ((const HVX_UVector *)row)[1];
      V pa = Q6_Vw_vmax_VwVw(Q6_Vw_vmax_VwVw(peak_vec(&v0, 1), peak_vec(&v1, 1)), F(1e-12f));
      float mxb[32] __attribute__((aligned(128))); *(V *)mxb = pa;
      float mx = mxb[0];
      scales[c] = mx * (1.0f / 32639.0f) * 256.0f * 0.125f;
      V inv = F(32639.0f / mx);
      V i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(v0, inv, magic), magic), lim), nlim);
      V i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(v1, inv, magic), magic), lim), nlim);
      V p01 = Q6_Vh_vpacke_VwVw(i1, i0);
      int16_t tmp[64] __attribute__((aligned(128))); *(V *)tmp = p01;
      km_copy_u32(q0 + c * 32, tmp, 16);
      km_copy_u32(q1 + c * 32, tmp + 32, 16);
    } else {
      scales[c] = 1e-12f;
      uint32_t *p0 = (uint32_t *)(q0 + c * 32), *p1 = (uint32_t *)(q1 + c * 32);
      for (int i = 0; i < 16; i++) { p0[i] = 0; p1[i] = 0; }
    }
  }
  km_pack_32x32_i16_hvx(q0, w_tile,        w_tile + 2048,        sum_hi, sum_lo, hi_w, lo_w);
  km_pack_32x32_i16_hvx(q1, w_tile + 1024, w_tile + 2048 + 1024, sum_hi, sum_lo, hi_w, lo_w);
  int32_t *w0 = (int32_t *)wd_tile, *w1 = (int32_t *)(wd_tile + 256), *w2 = (int32_t *)(wd_tile + 512);
  float *sc = (float *)(wd_tile + 768), *bi = (float *)(wd_tile + 896);
  for (int c = 0; c < 32; c++) {
    w0[c] = 7 << 10;  w0[32 + c] = -128 * sum_hi[c] + (1 << 24);
    w1[c] = 16 << 10; w1[32 + c] = -128 * sum_hi[c];
    w2[c] = 11 << 10; w2[32 + c] = -128 * sum_lo[c] + (1 << 20);
    sc[c] = scales[c];
    bi[c] = 0.0f;
  }
}

/* Pack 1 V slot (up to 32 rows of 64 f32) -> 4096B [t0_hi(1KB), t0_lo(1KB), t1_hi(1KB), t1_lo(1KB)]
   + 160 f32 meta [sum_hi(64 i32), sum_lo(64 i32), sv(f32), pad(31)] using 3-op HVX vshuff! */
static void km_pack_v_slot(const float *V_rows, int nrows, uint8_t *slot_w, float *slot_meta) {
  const V absm = Q6_V_vsplat_R(0x7fffffff);
  V mxv = F(1e-12f);
  for (int k = 0; k < nrows; k++) {
    const HVX_UVector *rp = (const HVX_UVector *)(V_rows + k * 64);
    mxv = Q6_Vw_vmax_VwVw(mxv, Q6_V_vand_VV(rp[0], absm));
    mxv = Q6_Vw_vmax_VwVw(mxv, Q6_V_vand_VV(rp[1], absm));
  }
  mxv = peak_vec(&mxv, 1);
  float mxb[32] __attribute__((aligned(128))); *(V *)mxb = mxv;
  float mx = mxb[0];
  float sv = mx * (1.0f / 32639.0f);
  V inv = F(32639.0f / mx);
  const V magic = F(MAGIC), lim = Q6_V_vsplat_R(32639), nlim = Q6_V_vsplat_R(-32639);
  const V half = Q6_Vh_vsplat_R(128), ones = Q6_Vb_vsplat_R(1), zero = Q6_V_vzero();

  V *t0_hi = (V *)(slot_w + 0);
  V *t0_lo = (V *)(slot_w + 1024);
  V *t1_hi = (V *)(slot_w + 2048);
  V *t1_lo = (V *)(slot_w + 3072);
  V sh0 = zero, sh1 = zero, sl0 = zero, sl1 = zero;

  for (int g = 0; g < 8; g++) {
    V rh[4], rl[4];
    for (int u = 0; u < 4; u++) {
      int k = g * 4 + u;
      if (k < nrows) {
        const HVX_UVector *rp = (const HVX_UVector *)(V_rows + k * 64);
        V i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(rp[0], inv, magic), magic), lim), nlim);
        V i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(maddf(rp[1], inv, magic), magic), lim), nlim);
        V q64 = Q6_Vh_vpacke_VwVw(i1, i0); /* 64 int16: c=0..63 */
        V qp = Q6_Vh_vadd_VhVh(q64, half);
        rh[u] = Q6_Vb_vpacko_VhVh(qp, qp);   /* bytes 0..63 = hi bytes for c=0..63 */
        rl[u] = Q6_Vb_vpacke_VhVh(q64, q64); /* bytes 0..63 = lo bytes for c=0..63 */
      } else {
        rh[u] = zero; rl[u] = zero;
      }
    }
    /* 3-op HVX 4x64 byte interleave -> exact HMX vector g for BOTH tiles (c=0..31 and c=32..63)! */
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

/* Assemble nt_v V slots into contiguous HMX v_w[2 * 2 * kt_v * 1024] + v_wd[2 * 1024] + sv_arr[kt_v] */
static void km_build_v_hmx(uint8_t *v_w, uint8_t *v_wd, float *sv_arr,
                           const uint8_t *cached_vw, const float *cached_vm, int n_cached,
                           const uint8_t *live_vw, const float *live_vm, int n_live, int kt_v) {
  const int plane = kt_v * 1024;
  V sh0 = Q6_V_vzero(), sh1 = Q6_V_vzero(), sl0 = Q6_V_vzero(), sl1 = Q6_V_vzero();
  for (int s = 0; s < kt_v; s++) {
    uint8_t *d0h = v_w + s * 1024;
    uint8_t *d0l = v_w + plane + s * 1024;
    uint8_t *d1h = v_w + 2 * plane + s * 1024;
    uint8_t *d1l = v_w + 3 * plane + s * 1024;
    if (s < n_cached) {
      const uint8_t *sw = cached_vw + s * 4096;
      const V *sm = (const V *)(cached_vm + s * 160);
      km_copy_v(d0h, sw + 0, 8);    km_copy_v(d0l, sw + 1024, 8);
      km_copy_v(d1h, sw + 2048, 8); km_copy_v(d1l, sw + 3072, 8);
      sh0 = Q6_Vw_vadd_VwVw(sh0, sm[0]); sh1 = Q6_Vw_vadd_VwVw(sh1, sm[1]);
      sl0 = Q6_Vw_vadd_VwVw(sl0, sm[2]); sl1 = Q6_Vw_vadd_VwVw(sl1, sm[3]);
      sv_arr[s] = cached_vm[s * 160 + 128];
    } else if (s < n_cached + n_live) {
      int ls = s - n_cached;
      const uint8_t *sw = live_vw + ls * 4096;
      const V *sm = (const V *)(live_vm + ls * 160);
      km_copy_v(d0h, sw + 0, 8);    km_copy_v(d0l, sw + 1024, 8);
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
  const V c24 = Q6_V_vsplat_R(1 << 24), c20 = Q6_V_vsplat_R(1 << 20);
  const V scv = F(256.0f), zv = Q6_V_vzero();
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

/* Shared HMX Q@K^T + HVX softmax + per-slot V-scale + HMX P@V (ALL HMX, zero scalar P@V!) */
static void km_head_attend_hmx(const float *Qh, const uint8_t *k_w, const uint8_t *k_wd,
                               const uint8_t *v_w, const uint8_t *v_wd, const float *sv_arr,
                               const float *bias, float *O_base, int out_stride, int head_off,
                               int QN, int KVN, int nt_k, int kt_v,
                               V *engine, uint8_t *tiles, float *scores, V *step_buf) {
  const int KVN_pad = kt_v * 32;
  const int v_plane = kt_v * 1024;
  for (int q0 = 0; q0 < QN; q0 += 32) {
    int qlen = QN - q0 < 32 ? QN - q0 : 32;
    /* 1. HMX Q@K^T */
    hmx_f32_quant_rows(Qh + q0 * 64, engine, step_buf, qlen, 64);
    for (int n = 0; n <= nt_k; n++) {
      if (n < nt_k) hmx_sums16(engine, k_w + n * 4096, tiles + (n & 1) * 6144, k_wd + n * 1024, 2 * 2048u - 1u, 2048);
      if (!n) continue;
      const uint8_t *t = k_wd + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;
      for (int r = 0; r < qlen; r++) ((V *)(scores + r * KVN_pad))[n - 1] = hmx_f32_unpack_row(set, t, step_buf[r], r, 2);
    }
    /* 2. Bias + HVX Softmax + multiply each 32-token slot s by sv_arr[s] */
    for (int r = 0; r < qlen; r++) {
      float *sr = scores + r * KVN_pad;
      if (bias) {
        const float *br = bias + (q0 + r) * KVN;
        int j = 0;
        for (; j + 32 <= KVN; j += 32) *(V *)(sr + j) = addf(*(const V *)(sr + j), *(const HVX_UVector *)(br + j));
        for (; j < KVN; j++) sr[j] += br[j];
      }
      for (int j = KVN; j < KVN_pad; j++) sr[j] = -1e30f;
      V mxv = F(-1e30f);
      for (int j = 0; j < KVN_pad; j += 32) mxv = Q6_Vsf_vmax_VsfVsf(mxv, *(const V *)(sr + j));
      V mx = F(km_hmax_v(mxv));
      V sumv = Q6_V_vzero();
      for (int j = 0; j < KVN_pad; j += 32) {
        V e = km_expf(subf(*(const V *)(sr + j), mx));
        *(V *)(sr + j) = e;
        sumv = Q6_Vqf32_vadd_Vqf32Vsf(sumv, e);
      }
      float inv = 1.0f / km_hsum_v(SF(sumv));
      for (int s = 0; s < kt_v; s++) ((V *)sr)[s] = mulf(((const V *)sr)[s], F(inv * sv_arr[s]));
    }
    /* 3. HMX (P * sv) @ V_q -> O_base[(q0+r)*out_stride + head_off] directly! */
    hmx_f32_quant_rows(scores, engine, step_buf, qlen, KVN_pad);
    for (int n = 0; n <= 2; n++) {
      if (n < 2) hmx_sums16(engine, v_w + n * 2 * v_plane, tiles + (n & 1) * 6144, v_wd + n * 1024, (unsigned)kt_v * 2048u - 1u, v_plane);
      if (!n) continue;
      const uint8_t *t = v_wd + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;
      for (int r = 0; r < qlen; r++) ((V *)(O_base + (q0 + r) * out_stride + head_off))[n - 1] = hmx_f32_unpack_row(set, t, step_buf[r], r, 2);
    }
  }
}

/* Temporal summarizer attention: 100% HMX + cached K & V slots + 100% cache-coherent! */
static void km_ts_attn_run(DspCtx *ctx, float *state, const float *Q, const float *K_new, const float *V_new,
                           const float *bias, float *O, int layer) {
  int slot = ((const int32_t *)(state + KM_OFF_HDR))[0];
  uint8_t *kw_cache = (uint8_t *)(state + KM_OFF_K_W) + layer * 8 * 8 * 4096;
  uint8_t *kwd_cache = (uint8_t *)(state + KM_OFF_K_WD) + layer * 8 * 8 * 1024;
  uint8_t *vw_cache = (uint8_t *)(state + KM_OFF_V_W) + layer * 8 * 8 * 4096;
  float *vm_cache = state + KM_OFF_V_META + layer * 8 * 8 * 160;

  uint8_t *vtcm = ctx->vtcm;
  uint8_t *k_w = vtcm;                           /* 10 * 4096 = 40 KB */
  uint8_t *k_wd = vtcm + (64 << 10);             /* 10 * 1024 = 10 KB */
  uint8_t *v_w = vtcm + (96 << 10);              /* 4 * 10 * 1024 = 40 KB */
  uint8_t *v_wd = vtcm + (192 << 10);            /* 2 * 1024 = 2 KB */
  V *engine = (V *)(vtcm + (208 << 10));
  uint8_t *tiles = vtcm + (256 << 10);
  float *scores = (float *)(vtcm + (288 << 10)); /* 32 * 320 * 4 = 40 KB */
  uint8_t *scratch = vtcm + (384 << 10);         /* 8 KB */
  V *step_buf = (V *)(vtcm + (400 << 10));       /* 4.5 KB */
  uint8_t *live_vw = vtcm + (416 << 10);         /* 2 * 4096 = 8 KB */
  float *live_vm = (float *)(vtcm + (432 << 10)); /* 2 * 160 f32 */
  float sv_arr[12];

  for (int h = 0; h < 8; h++) {
    /* 1. Coherent copy of 8 cached K tiles + pack 2 new K tiles */
    km_copy_v(k_w, kw_cache + h * 8 * 4096, 8 * 32);
    km_copy_v(k_wd, kwd_cache + h * 8 * 1024, 8 * 8);
    const float *Kh = K_new + h * 64 * 64;
    km_pack_k_tile(Kh,           32, k_w + 8 * 4096, k_wd + 8 * 1024, scratch);
    km_pack_k_tile(Kh + 32 * 64, 32, k_w + 9 * 4096, k_wd + 9 * 1024, scratch);

    /* 2. Pack 2 new V slots (3-op HVX vshuff!) & assemble 10 V slots into HMX v_w/v_wd */
    const float *Vh = V_new + h * 64 * 64;
    km_pack_v_slot(Vh,           32, live_vw,        live_vm);
    km_pack_v_slot(Vh + 32 * 64, 32, live_vw + 4096, live_vm + 160);
    km_build_v_hmx(v_w, v_wd, sv_arr, vw_cache + h * 8 * 4096, vm_cache + h * 8 * 160, 8, live_vw, live_vm, 2, 10);

    /* 3. HMX Q@K^T + softmax + HMX P@V -> O[64, 512] */
    km_head_attend_hmx(Q + h * 64 * 64, k_w, k_wd, v_w, v_wd, sv_arr, bias, O, 512, h * 64, 64, 320, 10, 10,
                       engine, tiles, scores, step_buf);

    /* 4. Commit slot's pre-packed K & V tiles back to state */
    km_copy_v(kw_cache + (h * 8 + slot) * 4096, k_w + 8 * 4096, 32);
    km_copy_v(kwd_cache + (h * 8 + slot) * 1024, k_wd + 8 * 1024, 8);
    km_copy_v(vw_cache + (h * 8 + slot) * 4096, live_vw, 32);
    km_copy_v(vm_cache + (h * 8 + slot) * 160, live_vm, 5);
  }
}

/* PDH context update: commits ctx_k[:32], ctx_v[:32] into slot AND pre-packs live ctx[32:64] once for all 3 PDH layers! */
static void km_pdh_ctx_update_run(DspCtx *ctx, float *state, const float *ctx_k, const float *ctx_v) {
  int slot = ((const int32_t *)(state + KM_OFF_HDR))[0];
  uint8_t *pkw = (uint8_t *)(state + KM_OFF_PDH_K_W);
  uint8_t *pkwd = (uint8_t *)(state + KM_OFF_PDH_K_WD);
  uint8_t *pvw = (uint8_t *)(state + KM_OFF_PDH_V_W);
  float *pvm = state + KM_OFF_PDH_V_M;
  uint8_t *scratch = ctx->vtcm;
  uint8_t *tmp_w = ctx->vtcm + (16 << 10);
  uint8_t *tmp_wd = ctx->vtcm + (24 << 10);
  float *tmp_vm = (float *)(ctx->vtcm + (32 << 10));
  for (int h = 0; h < 4; h++) {
    const float *Kh = ctx_k + h * 64 * 64;
    const float *Vh = ctx_v + h * 64 * 64;
    km_pack_k_tile(Kh,           32, tmp_w, tmp_wd, scratch);
    km_copy_v(pkw + (h * 9 + slot) * 4096, tmp_w, 32);
    km_copy_v(pkwd + (h * 9 + slot) * 1024, tmp_wd, 8);
    km_pack_k_tile(Kh + 32 * 64, 32, tmp_w, tmp_wd, scratch);
    km_copy_v(pkw + (h * 9 + 8) * 4096, tmp_w, 32);
    km_copy_v(pkwd + (h * 9 + 8) * 1024, tmp_wd, 8);

    km_pack_v_slot(Vh,           32, tmp_w, tmp_vm);
    km_copy_v(pvw + (h * 9 + slot) * 4096, tmp_w, 32);
    km_copy_v(pvm + (h * 9 + slot) * 160, tmp_vm, 5);
    km_pack_v_slot(Vh + 32 * 64, 32, tmp_w, tmp_vm);
    km_copy_v(pvw + (h * 9 + 8) * 4096, tmp_w, 32);
    km_copy_v(pvm + (h * 9 + 8) * 160, tmp_vm, 5);
  }
}

/* PDH attention: uses 9 pre-packed ctx K & V slots from state, packs only 36 self tokens (2 slots!), 100% HMX! */
static void km_pdh_attn_run(DspCtx *ctx, const float *state, const float *Q, const float *self_K,
                            const float *self_V, const float *bias, float *O) {
  const uint8_t *pkw = (const uint8_t *)(state + KM_OFF_PDH_K_W);
  const uint8_t *pkwd = (const uint8_t *)(state + KM_OFF_PDH_K_WD);
  const uint8_t *pvw = (const uint8_t *)(state + KM_OFF_PDH_V_W);
  const float *pvm = state + KM_OFF_PDH_V_M;

  uint8_t *vtcm = ctx->vtcm;
  uint8_t *k_w = vtcm;                           /* 11 * 4096 = 44 KB */
  uint8_t *k_wd = vtcm + (64 << 10);             /* 11 * 1024 = 11 KB */
  uint8_t *v_w = vtcm + (96 << 10);              /* 4 * 12 * 1024 = 48 KB */
  uint8_t *v_wd = vtcm + (192 << 10);            /* 2 * 1024 = 2 KB */
  V *engine = (V *)(vtcm + (208 << 10));
  uint8_t *tiles = vtcm + (256 << 10);
  float *scores = (float *)(vtcm + (288 << 10)); /* 32 * 384 * 4 = 48 KB */
  uint8_t *scratch = vtcm + (384 << 10);
  V *step_buf = (V *)(vtcm + (400 << 10));
  uint8_t *live_vw = vtcm + (416 << 10);
  float *live_vm = (float *)(vtcm + (432 << 10));
  float sv_arr[12];

  for (int h = 0; h < 4; h++) {
    km_copy_v(k_w, pkw + h * 9 * 4096, 9 * 32);
    km_copy_v(k_wd, pkwd + h * 9 * 1024, 9 * 8);
    const float *Kh = self_K + h * 36 * 64;
    km_pack_k_tile(Kh,           32, k_w + 9 * 4096,  k_wd + 9 * 1024,  scratch);
    km_pack_k_tile(Kh + 32 * 64, 4,  k_w + 10 * 4096, k_wd + 10 * 1024, scratch);

    const float *Vh = self_V + h * 36 * 64;
    km_pack_v_slot(Vh,           32, live_vw,        live_vm);
    km_pack_v_slot(Vh + 32 * 64, 4,  live_vw + 4096, live_vm + 160);
    km_build_v_hmx(v_w, v_wd, sv_arr, pvw + h * 9 * 4096, pvm + h * 9 * 160, 9, live_vw, live_vm, 2, 12);

    km_head_attend_hmx(Q + h * 36 * 64, k_w, k_wd, v_w, v_wd, sv_arr, bias, O, 256, h * 64, 36, 324, 11, 12,
                       engine, tiles, scores, step_buf);
  }
}

/* ***** State ring-buffer update & input prep ***** */
static void km_state_reset_run(float *state) {
  km_zero_v(state, 1315552 / 32);
  uint8_t *kwd = (uint8_t *)(state + KM_OFF_K_WD);
  for (int i = 0; i < 4 * 8 * 8; i++) km_init_zero_wd(kwd + i * 1024);
  uint8_t *pkwd = (uint8_t *)(state + KM_OFF_PDH_K_WD);
  for (int i = 0; i < 4 * 9; i++) km_init_zero_wd(pkwd + i * 1024);
}

static void km_state_step_run(float *state, const float *feat, const float *mn, const float *desire,
                              const int32_t *desire_idx, const float *tpos_hist, const float *act_bias,
                              float *hist_feat_out, float *hist_mn_out, float *d_k_out, float *d_live_out,
                              float *tpos_k_out, float *bias_out) {
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  int slot = hdr[0];
  int fq_head = hdr[1];
  float *dq = state + KM_OFF_DESIRE;
  float *fq = state + KM_OFF_FEAT;
  float *mq = state + KM_OFF_MN;

  int phys = (fq_head + 2 + 4 * slot) & 31;
  km_copy_v(hist_feat_out, fq + phys * 16384, 512);
  km_copy_v(hist_mn_out, mq + phys * 128, 4);
  km_copy_v(tpos_k_out, tpos_hist + slot * 512, 16);

  km_copy_v(fq + fq_head * 16384, feat, 512);
  km_copy_v(mq + fq_head * 128, mn, 4);
  hdr[1] = (fq_head + 1) & 31;

  for (int i = 0; i < 131 * 8; i++) dq[i] = dq[i + 8];
  for (int j = 0; j < 8; j++) dq[131 * 8 + j] = desire[j];
  float d33[33 * 8];
  for (int g = 0; g < 33; g++) {
    for (int j = 0; j < 8; j++) {
      float m = dq[(g * 4 + 0) * 8 + j];
      for (int u = 1; u < 4; u++) { float v = dq[(g * 4 + u) * 8 + j]; if (v > m) m = v; }
      d33[g * 8 + j] = m;
    }
  }
  for (int p = 0; p < 25; p++) {
    int ik = desire_idx[slot * 25 + p];
    int il = desire_idx[8 * 25 + p];
    for (int j = 0; j < 8; j++) {
      d_k_out[p * 8 + j] = d33[ik * 8 + j];
      d_live_out[p * 8 + j] = d33[il * 8 + j];
    }
  }

  float left_k[256] __attribute__((aligned(128))), left_live[256] __attribute__((aligned(128)));
  for (int s = 0; s < 8; s++) {
    float bk = (s < slot) ? 0.0f : -10000.0f;
    float bl = (s == slot) ? -10000.0f : 0.0f;
    for (int t = 0; t < 32; t++) { left_k[s * 32 + t] = bk; left_live[s * 32 + t] = bl; }
  }
  for (int r = 0; r < 64; r++) {
    km_copy_v(bias_out + r * 320, (r < 32) ? left_k : left_live, 8);
    km_copy_v(bias_out + r * 320 + 256, act_bias + r * 64, 2);
  }
}

static void km_state_advance_slot_run(float *state) {
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  hdr[0] = (hdr[0] + 1) & 7;
}

/* ***** Fast Pure-HVX + HMX Map Encoder: [256, 256] f32 -> [1024] f32 (zero-map fast path) ***** */
static void km_gn_silu(float *x, const float *gw, const float *gb, int C, int HW, int G) {
  const int cg = C / G;
  const int gsz = cg * HW;
  const float inv_g = 1.0f / (float)gsz;
  for (int g = 0; g < G; g++) {
    float *gp = x + g * gsz;
    V s = Q6_V_vzero();
    for (int i = 0; i < gsz; i += 32) s = Q6_Vqf32_vadd_Vqf32Vsf(s, *(const V *)(gp + i));
    V mu = F(km_hsum_v(SF(s)) * inv_g);
    V vv = Q6_V_vzero();
    for (int i = 0; i < gsz; i += 32) {
      V d = subf(*(const V *)(gp + i), mu);
      vv = Q6_Vqf32_vadd_Vqf32Vqf32(vv, Q6_Vqf32_vmpy_VsfVsf(d, d));
    }
    V rsd = roots_vec(F(km_hsum_v(SF(vv)) * inv_g + 1e-5f));
    for (int c = 0; c < cg; c++) {
      int ch = g * cg + c;
      float *cp = gp + c * HW;
      V scale = mulf(rsd, F(gw[ch])), bias = F(gb[ch]);
      for (int i = 0; i < HW; i += 32) {
        V v = maddf(subf(*(const V *)(cp + i), mu), scale, bias);
        *(V *)(cp + i) = km_silu_v(v);
      }
    }
  }
}

/* Generic pure-HVX 3x3 stride-2 conv for oW multiple of 32 (conv0: 1->16 128x128, conv1: 16->32 64x64, conv2: 32->64 32x32) */
static void km_conv3x3s2_hvx(DspCtx *ctx, const float *in_chw, const float *w_f32, float *out_chw,
                             int in_c, int out_c, int H, int W, float in_scale) {
  const int oH = H / 2, oW = W / 2, nblk = oW / 32;
  const V zero = Q6_V_vzero(), scv = F(in_scale);
  /* VTCM holds extracted 9-tap vectors for all in_c channels at one (oy, blk): in_c * 9 * 128B <= 36 KB! */
  V *in9 = (V *)ctx->vtcm;

  for (int oy = 0; oy < oH; oy++) {
    for (int blk = 0; blk < nblk; blk++) {
      /* Extract 9 HVX vectors per input channel ONCE for all out_c! */
      for (int ic = 0; ic < in_c; ic++) {
        const float *cp = in_chw + ic * H * W;
        const V *r0 = (oy > 0) ? (const V *)(cp + (2 * oy - 1) * W) : 0;
        const V *r1 = (const V *)(cp + (2 * oy) * W);
        const V *r2 = (const V *)(cp + (2 * oy + 1) * W);
        V *dst = in9 + ic * 9;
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
        if (in_scale != 1.0f) {
          l0 = mulf(l0, scv); c0 = mulf(c0, scv); o0 = mulf(o0, scv);
          l1 = mulf(l1, scv); c1 = mulf(c1, scv); o1 = mulf(o1, scv);
          l2 = mulf(l2, scv); c2 = mulf(c2, scv); o2 = mulf(o2, scv);
        }
        dst[0] = l0; dst[1] = c0; dst[2] = o0;
        dst[3] = l1; dst[4] = c1; dst[5] = o1;
        dst[6] = l2; dst[7] = c2; dst[8] = o2;
      }
      /* Accumulate 4 output channels at a time to reuse in9 vectors in registers! */
      for (int oc = 0; oc < out_c; oc += 4) {
        V a0 = zero, a1 = zero, a2 = zero, a3 = zero;
        const float *w0 = w_f32 + (oc + 0) * in_c * 9;
        const float *w1 = w_f32 + (oc + 1) * in_c * 9;
        const float *w2 = w_f32 + (oc + 2) * in_c * 9;
        const float *w3 = w_f32 + (oc + 3) * in_c * 9;
        for (int ic = 0; ic < in_c; ic++) {
          const V *iv = in9 + ic * 9;
          for (int k = 0; k < 9; k++) {
            V x = iv[k];
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(x, F(w0[k])));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(x, F(w1[k])));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(x, F(w2[k])));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(x, F(w3[k])));
          }
          w0 += 9; w1 += 9; w2 += 9; w3 += 9;
        }
        *(V *)(out_chw + (oc + 0) * oH * oW + oy * oW + blk * 32) = SF(a0);
        *(V *)(out_chw + (oc + 1) * oH * oW + oy * oW + blk * 32) = SF(a1);
        *(V *)(out_chw + (oc + 2) * oH * oW + oy * oW + blk * 32) = SF(a2);
        *(V *)(out_chw + (oc + 3) * oH * oW + oy * oW + blk * 32) = SF(a3);
      }
    }
  }
}

/* Conv3 (64->64, 32x32 -> 16x16) via im2col + 16-bit HMX (only 256 sites = 8 blocks -> ~1.5 ms) */
static void km_conv3x3s2_hmx(DspCtx *ctx, const float *in_chw, int in_c, int H, int W,
                             const uint8_t *w_hmx, int out_c, float *out_chw) {
  const int oH = H / 2, oW = W / 2, oHW = oH * oW;
  const int K = in_c * 9, K_pad = (K + 63) & ~63;
  const int kt = K_pad / 32, nt = out_c / 32;
  const int plane = kt * 1024;
  uint8_t *vtcm = ctx->vtcm;
  const int w_bytes = nt * (2 * plane + 1024);
  dma_to_vtcm(w_hmx, vtcm, (uint32_t)w_bytes);
  const uint8_t *w_vtcm = vtcm;
  const uint8_t *wd_vtcm = vtcm + nt * 2 * plane;
  V *engine = (V *)(vtcm + (128 << 10));
  uint8_t *tiles = vtcm + (256 << 10);
  float *patch = (float *)(vtcm + (288 << 10));
  float *yblk = (float *)(vtcm + (384 << 10));
  V *step_buf = (V *)(vtcm + (400 << 10));

  for (int pos0 = 0; pos0 < oHW; pos0 += 32) {
    const int npos = oHW - pos0 < 32 ? oHW - pos0 : 32;
    for (int r = 0; r < npos; r++) {
      int pos = pos0 + r;
      int oy = pos / oW, ox = pos % oW;
      int iy0 = oy * 2 - 1, ix0 = ox * 2 - 1;
      float *dst = patch + r * K_pad;
      if (oy > 0 && ox > 0 && ix0 + 2 < W && iy0 + 2 < H) {
        int k = 0;
        for (int ic = 0; ic < in_c; ic++) {
          const float *p0 = in_chw + ic * H * W + iy0 * W + ix0;
          const float *p1 = p0 + W, *p2 = p1 + W;
          dst[k] = p0[0]; dst[k + 1] = p0[1]; dst[k + 2] = p0[2];
          dst[k + 3] = p1[0]; dst[k + 4] = p1[1]; dst[k + 5] = p1[2];
          dst[k + 6] = p2[0]; dst[k + 7] = p2[1]; dst[k + 8] = p2[2];
          k += 9;
        }
        for (; k < K_pad; k++) dst[k] = 0.0f;
      } else {
        int k = 0;
        for (int ic = 0; ic < in_c; ic++) {
          const float *cp = in_chw + ic * H * W;
          for (int ky = 0; ky < 3; ky++) {
            int iy = iy0 + ky;
            if ((unsigned)iy >= (unsigned)H) {
              dst[k++] = 0.0f; dst[k++] = 0.0f; dst[k++] = 0.0f;
            } else {
              const float *rp = cp + iy * W;
              dst[k++] = ((unsigned)(ix0 + 0) < (unsigned)W) ? rp[ix0 + 0] : 0.0f;
              dst[k++] = ((unsigned)(ix0 + 1) < (unsigned)W) ? rp[ix0 + 1] : 0.0f;
              dst[k++] = ((unsigned)(ix0 + 2) < (unsigned)W) ? rp[ix0 + 2] : 0.0f;
            }
          }
        }
        for (; k < K_pad; k++) dst[k] = 0.0f;
      }
    }
    hmx_f32_quant_rows(patch, engine, step_buf, npos, K_pad);
    for (int n = 0; n <= nt; n++) {
      if (n < nt) hmx_sums16(engine, w_vtcm + n * 2 * plane, tiles + (n & 1) * 6144, wd_vtcm + n * 1024, (unsigned)kt * 2048u - 1u, plane);
      if (!n) continue;
      const uint8_t *t = wd_vtcm + (n - 1) * 1024, *set = tiles + ((n - 1) & 1) * 6144;
      for (int r = 0; r < npos; r++) ((V *)(yblk + r * out_c))[n - 1] = hmx_f32_unpack_row(set, t, step_buf[r], r, 2);
    }
    for (int c = 0; c < out_c; c++) {
      float *op = out_chw + c * oHW + pos0;
      for (int r = 0; r < npos; r++) op[r] = yblk[r * out_c + c];
    }
  }
}

static void km_map_encoder_run(DspCtx *ctx, float *state, const float *nav_map, float *scratch, const float *w0,
                               const float *w1_f32, const float *w2_f32, const uint8_t *w3_hmx,
                               const float *gn_params, const float *zero_out, float *out_1024) {
  V acc = Q6_V_vzero();
  const V *mv = (const V *)nav_map;
  for (int i = 0; i < 2048; i++) acc = Q6_V_vor_VV(acc, mv[i]);
  uint32_t any[32] __attribute__((aligned(128))); *(V *)any = acc;
  uint32_t nz = 0; for (int i = 0; i < 32; i++) nz |= any[i];
  if (!nz) {
    km_copy_v(out_1024, zero_out, 32);
    return;
  }
  /* Bit-exact cache hit when mapsd frame hasn't changed since last frame (0.04 ms vs 9.5 ms!) */
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  float *last_map = state + KM_OFF_LAST_MAP;
  float *last_mout = state + KM_OFF_LAST_MOUT;
  if (hdr[2]) {
    V diff = Q6_V_vzero();
    const V *lv = (const V *)last_map;
    for (int i = 0; i < 2048; i++) diff = Q6_V_vor_VV(diff, Q6_V_vxor_VV(mv[i], lv[i]));
    *(V *)any = diff;
    uint32_t d = 0; for (int i = 0; i < 32; i++) d |= any[i];
    if (!d) {
      km_copy_v(out_1024, last_mout, 32);
      return;
    }
  }
  float *b0 = scratch;
  float *b1 = scratch + 262144;
  km_conv3x3s2_hvx(ctx, nav_map, w0, b0, 1, 16, 256, 256, 1.0f / 255.0f);
  km_gn_silu(b0, gn_params + 0, gn_params + 16, 16, 128 * 128, 4);
  km_conv3x3s2_hvx(ctx, b0, w1_f32, b1, 16, 32, 128, 128, 1.0f);
  km_gn_silu(b1, gn_params + 32, gn_params + 64, 32, 64 * 64, 8);
  km_conv3x3s2_hvx(ctx, b1, w2_f32, b0, 32, 64, 64, 64, 1.0f);
  km_gn_silu(b0, gn_params + 96, gn_params + 160, 64, 32 * 32, 8);
  km_conv3x3s2_hmx(ctx, b0, 64, 32, 32, w3_hmx, 64, b1);
  km_gn_silu(b1, gn_params + 224, gn_params + 288, 64, 16 * 16, 8);

  for (int c = 0; c < 64; c++) {
    const float *cp = b1 + c * 256;
    float *op = out_1024 + c * 16;
    for (int py = 0; py < 4; py++) {
      for (int px = 0; px < 4; px++) {
        float s = 0.0f;
        for (int dy = 0; dy < 4; dy++)
          for (int dx = 0; dx < 4; dx++)
            s += cp[(py * 4 + dy) * 16 + (px * 4 + dx)];
        op[py * 4 + px] = s * (1.0f / 16.0f);
      }
    }
  }
  km_copy_v(last_map, nav_map, 2048);
  km_copy_v(last_mout, out_1024, 32);
  hdr[2] = 1;
}
"""


def km_layernorm(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
  dim = int(x.shape[-1])
  rows = int(x.numel()) // dim
  assert dim % 32 == 0
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(f"km_ln_{rows}x{dim}", toplevel=KMODEL_OPS_C,
                   body=f"km_layernorm_run((const float *)$1, (const float *)$2, (const float *)$3, (float *)$0, {rows}, {dim});")
  return Tensor.custom_kernel(out, x, w, b, fxn=fxn)[0]


def km_rmsnorm(x: Tensor, w: Tensor) -> Tensor:
  dim = int(x.shape[-1])
  rows = int(x.numel()) // dim
  assert dim % 32 == 0
  out = Tensor.empty(*x.shape, dtype=dtypes.float, device=x.device)
  fxn = dsp_kernel(f"km_rms_{rows}x{dim}", toplevel=KMODEL_OPS_C,
                   body=f"km_rmsnorm_run((const float *)$1, (const float *)$2, (float *)$0, {rows}, {dim});")
  return Tensor.custom_kernel(out, x, w, fxn=fxn)[0]


def km_state_reset(state: Tensor) -> Tensor:
  fxn = dsp_kernel("km_state_reset", toplevel=KMODEL_OPS_C, body="km_state_reset_run((float *)$0);")
  return Tensor.custom_kernel(state, fxn=fxn)[0]


def km_state_step(state: Tensor, feat: Tensor, mn: Tensor, desire: Tensor,
                  desire_idx: Tensor, tpos_hist: Tensor, act_bias: Tensor) -> tuple[Tensor, ...]:
  dev = state.device
  hist_feat = Tensor.empty(32, 512, dtype=dtypes.float, device=dev)
  hist_mn = Tensor.empty(128, dtype=dtypes.float, device=dev)
  d_k = Tensor.empty(200, dtype=dtypes.float, device=dev)
  d_live = Tensor.empty(200, dtype=dtypes.float, device=dev)
  tpos_k = Tensor.empty(512, dtype=dtypes.float, device=dev)
  attn_bias = Tensor.empty(64, 320, dtype=dtypes.float, device=dev)
  fxn = dsp_kernel(
    "km_state_step",
    toplevel=KMODEL_OPS_C,
    body="km_state_step_run((float *)$0, (const float *)$7, (const float *)$8, (const float *)$9, "
         "(const int32_t *)$10, (const float *)$11, (const float *)$12, "
         "(float *)$1, (float *)$2, (float *)$3, (float *)$4, (float *)$5, (float *)$6);",
  )
  res = Tensor.custom_kernel(state, hist_feat, hist_mn, d_k, d_live, tpos_k, attn_bias,
                             feat, mn, desire, desire_idx, tpos_hist, act_bias, fxn=fxn)
  return res[:7]


def km_ts_attn(state: Tensor, q: Tensor, k_new: Tensor, v_new: Tensor, bias: Tensor, layer: int) -> tuple[Tensor, Tensor]:
  out = Tensor.empty(64, 512, dtype=dtypes.float, device=state.device)
  fxn = dsp_kernel(
    f"km_ts_attn_l{layer}",
    toplevel=KMODEL_OPS_C,
    body=f"km_ts_attn_run(dsp_ctx, (float *)$1, (const float *)$2, (const float *)$3, (const float *)$4, (const float *)$5, (float *)$0, {layer});",
  )
  o_t, st_t = Tensor.custom_kernel(out, state, q, k_new, v_new, bias, fxn=fxn)[:2]
  return o_t, st_t


def km_pdh_ctx_update(state: Tensor, ctx_k: Tensor, ctx_v: Tensor) -> Tensor:
  fxn = dsp_kernel(
    "km_pdh_ctx_update",
    toplevel=KMODEL_OPS_C,
    body="km_pdh_ctx_update_run(dsp_ctx, (float *)$0, (const float *)$1, (const float *)$2);",
  )
  return Tensor.custom_kernel(state, ctx_k, ctx_v, fxn=fxn)[0]


def km_pdh_attn(state: Tensor, q: Tensor, self_k: Tensor, self_v: Tensor, bias: Tensor, layer: int) -> Tensor:
  out = Tensor.empty(36, 256, dtype=dtypes.float, device=q.device)
  fxn = dsp_kernel(
    f"km_pdh_attn_l{layer}",
    toplevel=KMODEL_OPS_C,
    body="km_pdh_attn_run(dsp_ctx, (const float *)$1, (const float *)$2, (const float *)$3, (const float *)$4, (const float *)$5, (float *)$0);",
  )
  return Tensor.custom_kernel(out, state, q, self_k, self_v, bias, fxn=fxn)[0]


def km_state_advance(state: Tensor) -> Tensor:
  fxn = dsp_kernel("km_state_advance", toplevel=KMODEL_OPS_C, body="km_state_advance_slot_run((float *)$0);")
  return Tensor.custom_kernel(state, fxn=fxn)[0]


def km_map_encoder(state: Tensor, nav_map: Tensor, scratch: Tensor, w0: Tensor, w1: Tensor, w2: Tensor, w3: Tensor,
                   gn_params: Tensor, zero_out: Tensor) -> tuple[Tensor, Tensor]:
  out = Tensor.empty(1024, dtype=dtypes.float, device=nav_map.device)
  fxn = dsp_kernel(
    "km_map_encoder",
    toplevel=KMODEL_OPS_C,
    body="km_map_encoder_run(dsp_ctx, (float *)$1, (const float *)$2, (float *)$3, (const float *)$4, "
         "(const float *)$5, (const float *)$6, (const uint8_t *)$7, (const float *)$8, (const float *)$9, (float *)$0);",
  )
  o_t, st_t = Tensor.custom_kernel(out, state, nav_map, scratch, w0, w1, w2, w3, gn_params, zero_out, fxn=fxn)[:2]
  return o_t, st_t
