# Hexagon v68 ultra-fast fused 2xHVX + HMX kernels for k-model (ONLY 3 kernels per frame + 1 prepare_next kernel!):
# - KM_COMMON_C: register-resident HVX math, Cody-Waite sin/cos, fast 16-bit HMX pair unpacker, quantizer
# - KM_MAP_C:    100% VTCM 2xHVX + 16-bit HMX NHWC map_encoder (~1.1 ms fresh, ~0.02 ms cached/zero)
# - KM_POLICY_C: single fused streaming kernel (km_policy_run) + inter-frame tok_k precompute (km_prepare_next_run):
#                * 8x128 KiB VTCM weight DMA prefetch ring (vtcm + 0..1024 KiB, 4x128 KiB during PDH)
#                * 16-bit HMX K/V streaming cache + 4-buffer pipelined 2xHVX+HMX attention in vtcm + 1024..1992 KiB
#                * Transactional prepare_next() fast path: 32-token tok_live ONLY on 99.5%+ frames, bit-exact 64-token fallback!
from __future__ import annotations
from tinygrad import Tensor, dtypes
from extra.hexagon.ops import dsp_kernel
from extra.hexagon.primitives import HMX_F32_C

# Persistent state layout (in float32 elements, all 128-byte aligned):
#   hdr:       32 f32 (0:slot, 1:fq_head, 2:map_valid, 3:prep_valid, 4:prep_slot, 5:prep_fq_head)
#   desire_q:  1088 f32
#   feat_q:    32 * 32 * 512 = 524288 f32
#   mn_q:      32 * 128 = 4096 f32
#   k_w (i16): 4 * 8 * 8 * 1024 = 262144 f32 (4096B/slot)
#   k_wd:      4 * 8 * 8 * 256  = 65536 f32  (1024B/slot)
#   v_w (i16): 4 * 8 * 4 * 8 * 256 = 262144 f32 (plane-split 4 planes x 8 slots x 1024B)
#   v_meta:    4 * 8 * 8 * 160  = 40960 f32  (sh0, sh1, sl0, sl1, sv, pad[31])
#   pdh_k_w:   4 * 9 * 1024     = 36864 f32
#   pdh_k_wd:  4 * 9 * 256      = 9216 f32
#   pdh_v_w:   4 * 4 * 9 * 256  = 36864 f32  (plane-split 4 planes x 9 slots x 1024B)
#   pdh_v_m:   4 * 9 * 160      = 5760 f32
#   prep_ctrl: 256 f32 (0..199:d_k, 200..201:tr, 202..203:at, 204..205:last_tr, 206..207:last_at)
#   prep_tr:   512 f32 (cached tr_emb[512] for fast path)
#   prep_at:   512 f32 (cached at_emb[512] for fast path)
#   prep_kw:   4 * 8 * 1024     = 32768 f32
#   prep_kwd:  4 * 8 * 256      = 8192 f32
#   prep_vw:   4 * 8 * 1024     = 32768 f32
#   prep_vm:   4 * 8 * 160      = 5120 f32
#   prep_pkw:  4 * 1024         = 4096 f32
#   prep_pkwd: 4 * 256          = 1024 f32
#   prep_pvw:  4 * 1024         = 4096 f32
#   prep_pvm:  4 * 160          = 640 f32
#   last_map:  65536 f32
#   last_mout: 1024 f32
#   work:      262144 f32 (1.0 MiB L2-hot intermediate activation workspace)
KMODEL_STATE_FLOATS = (
  32 + 1088 + 524288 + 4096
  + 262144 + 65536 + 262144 + 40960
  + 36864 + 9216 + 36864 + 5760
  + 256 + 512 + 512 + 32768 + 8192 + 32768 + 5120 + 4096 + 1024 + 4096 + 640
  + 65536 + 1024 + 262144
)  # 1,667,680 f32 (6.36 MiB)

KM_COMMON_C = HMX_F32_C + r"""
enum {
  KM_OFF_HDR       = 0,
  KM_OFF_DESIRE    = 32,
  KM_OFF_FEAT      = 32 + 1088,
  KM_OFF_MN        = 32 + 1088 + 524288,
  KM_OFF_K_W       = 32 + 1088 + 524288 + 4096,
  KM_OFF_K_WD      = KM_OFF_K_W + 262144,
  KM_OFF_V_W       = KM_OFF_K_WD + 65536,
  KM_OFF_V_META    = KM_OFF_V_W + 262144,
  KM_OFF_PDH_K_W   = KM_OFF_V_META + 40960,
  KM_OFF_PDH_K_WD  = KM_OFF_PDH_K_W + 36864,
  KM_OFF_PDH_V_W   = KM_OFF_PDH_K_WD + 9216,
  KM_OFF_PDH_V_M   = KM_OFF_PDH_V_W + 36864,
  KM_OFF_PREP_CTRL = KM_OFF_PDH_V_M + 5760,
  KM_OFF_PREP_TR   = KM_OFF_PREP_CTRL + 256,
  KM_OFF_PREP_AT   = KM_OFF_PREP_TR + 512,
  KM_OFF_PREP_KW   = KM_OFF_PREP_AT + 512,
  KM_OFF_PREP_KWD  = KM_OFF_PREP_KW + 32768,
  KM_OFF_PREP_VW   = KM_OFF_PREP_KWD + 8192,
  KM_OFF_PREP_VM   = KM_OFF_PREP_VW + 32768,
  KM_OFF_PREP_PKW  = KM_OFF_PREP_VM + 5120,
  KM_OFF_PREP_PKWD = KM_OFF_PREP_PKW + 4096,
  KM_OFF_PREP_PVW  = KM_OFF_PREP_PKWD + 1024,
  KM_OFF_PREP_PVM  = KM_OFF_PREP_PVW + 4096,
  KM_OFF_LAST_MAP  = KM_OFF_PREP_PVM + 640,
  KM_OFF_LAST_MOUT = KM_OFF_LAST_MAP + 65536,
  KM_OFF_WORK      = KM_OFF_LAST_MOUT + 1024,
};

static inline void km_copy_v(void *dst, const void *src, int n_vecs) {
  V *d = (V *)dst; const HVX_UVector *s = (const HVX_UVector *)src;
  for (int i = 0; i < n_vecs; i++) d[i] = s[i];
}
static inline void km_zero_v(void *dst, int n_vecs) {
  V *d = (V *)dst; const V z = Q6_V_vzero();
  for (int i = 0; i < n_vecs; i++) d[i] = z;
}

/* Unpack 2 adjacent rows (2*r2, 2*r2+1) of a 16-bit HMX tile in one pass (1 volatile load each, zero branch!) */
static inline void km_unpack_pair16(const uint8_t *set, const uint8_t *words, V sa, V sb, int r2, V *ya, V *yb) {
  const V high = Q6_V_vsplat_R(0xffff), half = Q6_V_vsplat_R(32768);
  const V c24 = Q6_V_vsplat_R(1 << 24), cl = Q6_V_vsplat_R((1 << 20) - 16 - 128);
  const V scale = ((const V *)words)[6], bias = ((const V *)words)[7];
  const V C = ((volatile V *)set)[r2], N = ((volatile V *)set)[16 + r2], L = ((volatile V *)set)[32 + r2];
  V ca = Q6_V_vand_VV(C, high), fa = Q6_V_vand_VV(N, high), la = Q6_V_vand_VV(L, high);
  V cb = Q6_Vuw_vlsr_VuwR(C, 16), fb = Q6_Vuw_vlsr_VuwR(N, 16), lb = Q6_Vuw_vlsr_VuwR(L, 16);
  V ka = Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(ca, 9), c24), fa);
  V kb = Q6_Vw_vsub_VwVw(Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(cb, 9), c24), fb);
  V tha = Q6_Vw_vadd_VwVw(fa, Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(ka, half), 16), 16));
  V thb = Q6_Vw_vadd_VwVw(fb, Q6_Vw_vasl_VwR(Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(kb, half), 16), 16));
  V tla = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(la, 5), cl);
  V tlb = Q6_Vw_vsub_VwVw(Q6_Vw_vasl_VwR(lb, 5), cl);
  *ya = maddf(mulf(maddf(to_float(tha), F(256.0f), to_float(tla)), scale), sa, bias);
  *yb = maddf(mulf(maddf(to_float(thb), F(256.0f), to_float(tlb)), scale), sb, bias);
}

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

static inline void km_quant_rows_pad(const float *in, int in_stride, int valid_in, int pad_in,
                                     V *engine, V *step, int r0, int r1) {
  const int kt = pad_in / 32;
  const int full_v = valid_in / 32, rem = valid_in & 31;
  const V sign = SIGN, magic = F(MAGIC), z = Q6_V_vzero(), absm = Q6_V_vsplat_R(0x7fffffff);
  V tail_mask = z;
  if (rem) {
    uint32_t mb[32] __attribute__((aligned(128)));
    for (int i = 0; i < 32; i++) mb[i] = (i < rem) ? 0xffffffffu : 0u;
    tail_mask = *(const V *)mb;
  }
  for (int r = r0; r < r1; r += 2) {
    const float *ra = in + r * in_stride;
    const float *rb = (r + 1 < r1) ? in + (r + 1) * in_stride : 0;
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
      V va = (k < full_v) ? ((const HVX_UVector *)ra)[k]
           : (k == full_v && rem ? Q6_V_vand_VV(((const HVX_UVector *)ra)[k], tail_mask) : z);
      V vb = rb ? ((k < full_v) ? ((const HVX_UVector *)rb)[k]
           : (k == full_v && rem ? Q6_V_vand_VV(((const HVX_UVector *)rb)[k], tail_mask) : z)) : z;
      V x = maddf(va, ia, magic), y = rb ? maddf(vb, ib, magic) : magic;
      engine[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(y, x), sign);
    }
  }
}
"""

# ***** 1. 100% VTCM 2xHVX + 16-bit HMX NHWC Map Encoder (~1.4 ms fresh, ~0.02 ms cached!) *****
KM_MAP_C = KM_COMMON_C + r"""
static struct {
  const float *nav_map, *w0, *gn, *zero_out;
  float *state, *out_1024, *b0, *b1, *patch, *gn_partials;
  uint8_t *w_vtcm, *tiles;
  const uint8_t *wd_vtcm;
  V *engine, *step, *silu_vtcm;
  int in_c, out_c, H, W, oH, oW, K_pad, kt, nt;
  const float *conv_in;
  float *conv_out;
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

static void km_map_gn_pass1_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int C = j->tiles, nvecs = j->sites;
  const V *x = (const V *)j->x;
  const int v0 = half * (nvecs / 2), v1 = v0 + (nvecs / 2);
  V *out = (V *)(g_km_map.gn_partials + half * 128);
  if (C <= 32) {
    V s = Q6_V_vzero(), s2 = Q6_V_vzero();
    for (int i = v0; i < v1; i++) {
      V v = x[i];
      s = Q6_Vqf32_vadd_Vqf32Vsf(s, v);
      s2 = Q6_Vqf32_vadd_Vqf32Vqf32(s2, Q6_Vqf32_vmpy_VsfVsf(v, v));
    }
    out[0] = SF(s); out[2] = SF(s2);
  } else {
    V s0 = Q6_V_vzero(), s1 = Q6_V_vzero(), q0 = Q6_V_vzero(), q1 = Q6_V_vzero();
    for (int i = v0; i < v1; i += 2) {
      V a = x[i], b = x[i + 1];
      s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, a); s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, b);
      q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_Vqf32_vmpy_VsfVsf(a, a));
      q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_Vqf32_vmpy_VsfVsf(b, b));
    }
    out[0] = SF(s0); out[1] = SF(s1); out[2] = SF(q0); out[3] = SF(q1);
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
    for (int i = v0; i < v1; i++) { V y = maddf(subf(x[i], mu0), sc0, bi0); x[i] = subf(POSITIVE_V(y), eval_curve(ABS_V(y), &cv)); }
  } else {
    const V mu1 = ((const HVX_UVector *)g_km_map.gn_mu)[1];
    const V sc1 = ((const HVX_UVector *)g_km_map.gn_sc)[1];
    const V bi1 = ((const HVX_UVector *)g_km_map.gn_bi)[1];
    for (int i = v0; i < v1; i += 2) {
      V y0 = maddf(subf(x[i], mu0), sc0, bi0), y1 = maddf(subf(x[i + 1], mu1), sc1, bi1);
      x[i]     = subf(POSITIVE_V(y0), eval_curve(ABS_V(y0), &cv));
      x[i + 1] = subf(POSITIVE_V(y1), eval_curve(ABS_V(y1), &cv));
    }
  }
}

__attribute__((noinline, target("no-hvx")))
static void km_map_gn_silu_nhwc(DspCtx *ctx, float *buf, const float *gw, const float *gb, int C, int HW, int G) {
  const int nvecs = (C * HW) / 32, cg = C / G;
  const float inv_g = 1.0f / (float)(cg * HW);
  DspJob j = {0}; j.x = buf; j.tiles = C; j.sites = nvecs;
  ctx->finish(ctx->post(km_map_gn_pass1_worker, &j, 2, 0, 0, 0, -1));
  float ch_sum[64], ch_sq[64];
  const float *p0 = g_km_map.gn_partials, *p1 = g_km_map.gn_partials + 128;
  if (C == 16) {
    for (int c = 0; c < 16; c++) {
      ch_sum[c] = p0[c] + p0[16 + c] + p1[c] + p1[16 + c];
      ch_sq[c]  = p0[64 + c] + p0[80 + c] + p1[64 + c] + p1[80 + c];
    }
  } else {
    for (int c = 0; c < C; c++) {
      ch_sum[c] = p0[c] + p1[c];
      ch_sq[c]  = p0[64 + c] + p1[64 + c];
    }
  }
  for (int g = 0; g < G; g++) {
    float s = 0.0f, s2 = 0.0f;
    for (int c = 0; c < cg; c++) { s += ch_sum[g * cg + c]; s2 += ch_sq[g * cg + c]; }
    float mu = s * inv_g;
    float vv = s2 * inv_g - mu * mu;
    if (vv < 0.0f) vv = 0.0f;
    float rsd = 1.0f / ctx->sqrtf_fn(vv + 1e-5f);
    for (int c = 0; c < cg; c++) {
      int ch = g * cg + c;
      g_km_map.gn_mu[ch] = mu; g_km_map.gn_sc[ch] = rsd * gw[ch]; g_km_map.gn_bi[ch] = gb[ch];
      if (C == 16) { g_km_map.gn_mu[16 + ch] = mu; g_km_map.gn_sc[16 + ch] = g_km_map.gn_sc[ch]; g_km_map.gn_bi[16 + ch] = g_km_map.gn_bi[ch]; }
    }
  }
  ctx->finish(ctx->post(km_map_gn_pass3_worker, &j, 2, 0, 0, 0, -1));
}

static void km_map_im2col_quant_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int blk = j->band, slot = blk & 1;
  const int in_c = g_km_map.in_c, H = g_km_map.H, W = g_km_map.W, oW = g_km_map.oW;
  const int K_pad = g_km_map.K_pad, kt = g_km_map.kt;
  const float *in = g_km_map.conv_in;
  const int r0 = half * 16, r1 = r0 + 16;
  const V zero = Q6_V_vzero();

  if (in_c == 16) {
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
      } else {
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

static void km_map_hmx_unpack16_worker(const DspJob *j, int worker, int half) {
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
    for (int r = r0; r < r1; r += 2) {
      V ya, yb;
      km_unpack_pair16(set, tw, step[r], step[r + 1], r >> 1, &ya, &yb);
      ((V *)(out + r * out_c))[n] = ya;
      ((V *)(out + (r + 1) * out_c))[n] = yb;
    }
  }
}

__attribute__((noinline, target("no-hvx")))
static void km_map_conv_hmx16(DspCtx *ctx, const float *in_nhwc, float *out_nhwc, const uint8_t *w_ddr,
                              int in_c, int out_c, int H, int W) {
  const int oH = H / 2, oW = W / 2, nblk = (oH * oW) / 32;
  const int K_pad = (in_c * 9 + 63) & ~63;
  const int kt = K_pad / 32, nt = out_c / 32;
  const int w_bytes = nt * (kt * 2048 + 1024);
  dma_to_vtcm(w_ddr, g_km_map.w_vtcm, (uint32_t)w_bytes);
  g_km_map.wd_vtcm = g_km_map.w_vtcm + nt * kt * 2048;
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
      DspJob jn = {0}; jn.band = blk + 1;
      prep_gid[s ^ 1] = ctx->post(km_map_im2col_quant_worker, &jn, 2, 0, 0, 0, unp_gid[s ^ 1]);
    }
    if (unp_gid[s] >= 0) ctx->finish(unp_gid[s]);
    for (int n = 0; n < nt; n++)
      hmx_sums16(g_km_map.engine + s * kt * 16, g_km_map.w_vtcm + n * kt * 2048,
                 g_km_map.tiles + (s * 2 + n) * 6144, g_km_map.wd_vtcm + n * 1024, (unsigned)kt * 2048u - 1u, kt * 1024);
    __asm__ volatile("{ syncht }" ::: "memory");
    DspJob ju = {0}; ju.band = blk;
    unp_gid[s] = ctx->post(km_map_hmx_unpack16_worker, &ju, 2, 0, 0, 0, -1);
  }
  if (unp_gid[0] >= 0) ctx->finish(unp_gid[0]);
  if (unp_gid[1] >= 0) ctx->finish(unp_gid[1]);
}

static void km_map_avgpool_worker(const DspJob *j, int worker, int cell) {
  (void)j; (void)worker;
  const int py = cell >> 2, px = cell & 3;
  const float *b1 = g_km_map.b1;
  V s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
  for (int dy = 0; dy < 4; dy++)
    for (int dx = 0; dx < 4; dx++) {
      const V *p = (const V *)(b1 + ((py * 4 + dy) * 16 + (px * 4 + dx)) * 64);
      s0 = Q6_Vqf32_vadd_Vqf32Vsf(s0, p[0]);
      s1 = Q6_Vqf32_vadd_Vqf32Vsf(s1, p[1]);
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

  uint8_t *const vtcm = ctx->vtcm;
  g_km_map.b0          = (float *)(vtcm + 0);            /* 1024 KiB */
  g_km_map.b1          = (float *)(vtcm + 1024 * 1024);  /*  512 KiB */
  g_km_map.w_vtcm      = vtcm + 1536 * 1024;             /*   64 KiB */
  g_km_map.engine      = (V *)(vtcm + 1632 * 1024);      /*   72 KiB */
  g_km_map.step        = (V *)(vtcm + 1712 * 1024);      /*    8 KiB */
  g_km_map.patch       = (float *)(vtcm + 1728 * 1024);  /*  144 KiB */
  g_km_map.tiles       = vtcm + 1888 * 1024;             /*   16 KiB */
  g_km_map.silu_vtcm   = (V *)(vtcm + 1920 * 1024);      /*  512 B */
  g_km_map.gn_partials = (float *)(vtcm + 1922 * 1024);  /*  512 B */
  dma_to_vtcm(silu_curve, g_km_map.silu_vtcm, 512);

  DspJob j0 = {0};
  ctx->finish(ctx->post(km_map_conv0_worker, &j0, 2, 0, 0, 0, -1));
  km_map_gn_silu_nhwc(ctx, g_km_map.b0, gn_params + 0,   gn_params + 16,  16, 128 * 128, 4);
  km_map_conv_hmx16(ctx, g_km_map.b0, g_km_map.b1, w1_hmx, 16, 32, 128, 128);
  km_map_gn_silu_nhwc(ctx, g_km_map.b1, gn_params + 32,  gn_params + 64,  32, 64 * 64,   8);
  km_map_conv_hmx16(ctx, g_km_map.b1, g_km_map.b0, w2_hmx, 32, 64, 64,  64);
  km_map_gn_silu_nhwc(ctx, g_km_map.b0, gn_params + 96,  gn_params + 160, 64, 32 * 32,   8);
  km_map_conv_hmx16(ctx, g_km_map.b0, g_km_map.b1, w3_hmx, 64, 64, 32,  32);
  km_map_gn_silu_nhwc(ctx, g_km_map.b1, gn_params + 224, gn_params + 288, 64, 16 * 16,   8);

  DspJob jp = {0};
  ctx->finish(ctx->post(km_map_avgpool_worker, &jp, 16, 0, 0, 0, -1));
  DspJob jsv = {0}; jsv.n = 1;
  ctx->finish(ctx->post(km_map_copy_worker, &jsv, 2, 0, 0, 0, -1));
  hdr[2] = 1;
}
"""

# ***** 2. Fused Streaming 2xHVX + HMX Policy Engine + Inter-Frame prepare_next() *****
KM_POLICY_C = KM_COMMON_C + r"""
/* Matrix & Vector IDs matching KModel.__init__ exact staging table */
enum {
  M_VH_SE1 = 0, M_VH_SE2, M_VH_HEAD,
  M_PP_M1_FC, M_PP_M1_PROJ, M_PP_M2_FC, M_PP_M2_PROJ, M_PP_FUSED,
  M_PP_POSE_FC, M_PP_POSE_PROJ, M_PP_POSE_FIN,
  M_TS_M1_FC, M_TS_M1_PROJ, M_TS_M2_FC, M_TS_M2_PROJ,
  M_MAP_PROJ, M_NAV_FC0, M_NAV_FC1,
  M_TS_DES0, M_TS_DES2, M_TS_TR0, M_TS_TR2, M_TS_AT0, M_TS_AT2, M_TS_NAV1, M_TS_NAV3,
  M_TS_L0_QKV, M_TS_L0_PROJ, M_TS_L0_FC, M_TS_L0_MPROJ,
  M_TS_L1_QKV, M_TS_L1_PROJ, M_TS_L1_FC, M_TS_L1_MPROJ,
  M_TS_L2_QKV, M_TS_L2_PROJ, M_TS_L2_FC, M_TS_L2_MPROJ,
  M_TS_L3_QKV, M_TS_L3_PROJ, M_TS_L3_FC, M_TS_L3_MPROJ,
  M_TH_PLAN_FC, M_TH_PLAN_PROJ, M_TH_PLAN_FIN,
  M_TH_LEAD_FC, M_TH_LEAD_PROJ, M_TH_LEAD_FIN,
  M_TH_LPROB_FC, M_TH_LPROB_PROJ, M_TH_LPROB_FIN,
  M_TH_DES_FC, M_TH_DES_PROJ, M_TH_DES_FIN,
  M_TH_ACT_FC, M_TH_ACT_PROJ, M_TH_ACT_FIN,
  M_PDH_CTX_KV, M_PDH_CIN0, M_PDH_CIN3,
  M_PDH_L0_QKV, M_PDH_L0_PROJ, M_PDH_L0_FC, M_PDH_L0_MPROJ,
  M_PDH_L1_QKV, M_PDH_L1_PROJ, M_PDH_L1_FC, M_PDH_L1_MPROJ,
  M_PDH_L2_QKV, M_PDH_L2_PROJ, M_PDH_L2_FC, M_PDH_L2_MPROJ,
  M_PDH_OUT_PROJ, M_PA_1, M_PA_3,
  M_COUNT
};

enum {
  V_GELU_ERF = 0, V_GELU_TANH, V_SILU,
  V_PP_M1_W, V_PP_M1_B, V_PP_M2_W, V_PP_M2_B, V_PP_POSE_W, V_PP_POSE_B, V_PP_POSE_SC,
  V_TS_M1_W, V_TS_M1_B, V_TS_M2_W, V_TS_M2_B,
  V_TS_TPOS_H, V_TS_TPOS_L, V_TS_SPOS, V_TS_NAVN_W, V_TS_NAVN_B, V_TS_ACT_BIAS, V_TS_DESIRE_IDX,
  V_TS_L0_BASE, /* 4 layers x 8 = 32 entries: AN_W, AN_B, QN_W, QN_B, KN_W, KN_B, MN_W, MN_B */
  V_TH_BASE = V_TS_L0_BASE + 32, /* 5 heads x 2 = 10 entries: NW, NB */
  V_TH_SC_PLAN = V_TH_BASE + 10, V_TH_SC_LEAD, V_TH_SC_ACT,
  V_PDH_CTX_N, V_PDH_CTX_KN, V_PDH_MASK495, V_PDH_MEAN495, V_PDH_STD495, V_PDH_INVSTD495,
  V_PDH_FREQS, V_PDH_CHUNK_POS, V_PDH_EXPAND1, V_PDH_CIN_N,
  V_PDH_L0_BASE, /* 3 layers x 4 = 12 entries: AN, QN, KN, MN */
  V_PDH_OUT_N = V_PDH_L0_BASE + 12, V_PA_NW, V_PA_NB, V_PA_GATE,
  V_COUNT
};

typedef struct {
  uint32_t w_off, sz_off;
  uint16_t n_chunks, in_f, pad_in, out_f, pad_out, planes;
} KmMatDesc;

typedef struct {
  KmMatDesc mats[M_COUNT];
  uint32_t vecs[V_COUNT];
} KmPolicyMeta;

/* VTCM layout for km_policy_run & km_prepare_next_run (2048 KiB total):
   0 .. 1024 KiB:     8 x 128 KiB weight DMA prefetch ring (PDH weights capped at 4 slots -> 512..887K holds KmPdhCtxVtcm16!)
   1024 .. 1992 KiB:  shared compute region:
                      - during kp_lin:   engine (1024..1152K) + step (1152..1168K) + tiles (1168..1264K)
                      - during TS attn:  4 x KmTsHeadBuf16  (4 * 188 KiB = 752 KiB, 1024..1776 KiB)
                      - during PDH attn: 4 x KmPdhHeadBuf16 (4 * 242 KiB = 968 KiB, 1024..1992 KiB)
   2004 .. 2016 KiB:  sg[1024] (4 KiB)
   2016 .. 2032 KiB:  act_bias[64, 64] (16 KiB, loaded once)
   2032 .. 2036 KiB:  3 curves: gelu_erf, gelu_tanh, silu (1.5 KiB, loaded once) */
enum {
  KM_VTCM_PDH_CTX  = 512 * 1024,
  KM_VTCM_LIN_ENG  = 1024 * 1024,
  KM_VTCM_LIN_STEP = 1152 * 1024,
  KM_VTCM_LIN_TILE = 1168 * 1024,
  KM_VTCM_ATTN_HB  = 1024 * 1024,
  KM_VTCM_SG       = 2004 * 1024,
  KM_VTCM_ACT_BIAS = 2016 * 1024,
  KM_VTCM_CURVES   = 2032 * 1024,
  KM_LIN_RING      = 16,
};

static volatile int g_kp_busy[KM_LIN_RING] __attribute__((aligned(64)));

typedef struct {
  DspDmaDesc dm[16] __attribute__((aligned(64)));
  DspDmaDesc *tail;
  int mat_id, queued, n_chunks;
  uint32_t byte_off;
} KmPref;

static struct {
  const float *in, *add_src, *scale_vec, *norm_w, *norm_b;
  float *out;
  const V *curve, *norm_curve;
  V *engine, *step;
  uint8_t *tiles;
  int brows, nblk, in_f, pad_in, out_f, pad_out, planes, act, add_mode, has_scale, norm_mode;
} g_kp_lin;

static inline V kp_lin_norm_row(const float *ra, int nv, int norm_mode, const V *nw, const V *nb, const Curve *cv, V *out_v) {
  const V absm = Q6_V_vsplat_R(0x7fffffff);
  V peak = F(1e-12f);
  if (norm_mode == 1) {
    const V inv_d = F(1.0f / (float)(nv * 32)), eps = F(1e-5f);
    V s = Q6_V_vzero();
    for (int k = 0; k < nv; k++) { V x = ((const HVX_UVector *)ra)[k]; out_v[k] = x; s = Q6_Vqf32_vadd_Vqf32Vsf(s, x); }
    V mu = mulf(km_hsum_vec(SF(s)), inv_d);
    V vv = Q6_V_vzero();
    for (int k = 0; k < nv; k++) { V d = subf(out_v[k], mu); out_v[k] = d; vv = Q6_Vqf32_vadd_Vqf32Vqf32(vv, Q6_Vqf32_vmpy_VsfVsf(d, d)); }
    V rsd = roots_vec(maddf(km_hsum_vec(SF(vv)), inv_d, eps));
    for (int k = 0; k < nv; k++) { V y = maddf(mulf(out_v[k], rsd), nw[k], nb[k]); out_v[k] = y; peak = Q6_Vw_vmax_VwVw(peak, Q6_V_vand_VV(y, absm)); }
  } else if (norm_mode == 2 || norm_mode == 4) {
    const V inv_d = F(1.0f / (float)(nv * 32)), eps = F(1e-5f);
    V vv = Q6_V_vzero();
    for (int k = 0; k < nv; k++) { V x = ((const HVX_UVector *)ra)[k]; out_v[k] = x; vv = Q6_Vqf32_vadd_Vqf32Vqf32(vv, Q6_Vqf32_vmpy_VsfVsf(x, x)); }
    V rsd = roots_vec(maddf(km_hsum_vec(SF(vv)), inv_d, eps));
    for (int k = 0; k < nv; k++) {
      V y = mulf(mulf(out_v[k], rsd), nw[k]);
      if (norm_mode == 4) y = subf(POSITIVE_V(y), eval_curve(ABS_V(y), cv));
      out_v[k] = y; peak = Q6_Vw_vmax_VwVw(peak, Q6_V_vand_VV(y, absm));
    }
  } else {
    /* norm_mode == 3: SwiGLU(a, b) where a = ra[0..nv-1], b = ra[nv..2*nv-1] */
    for (int k = 0; k < nv; k++) {
      V a = ((const HVX_UVector *)ra)[k], b = ((const HVX_UVector *)ra)[nv + k];
      V y = mulf(subf(POSITIVE_V(a), eval_curve(ABS_V(a), cv)), b);
      out_v[k] = y; peak = Q6_Vw_vmax_VwVw(peak, Q6_V_vand_VV(y, absm));
    }
  }
  return peak;
}

static void kp_lin_quant_worker(const DspJob *j, int worker, int i) {
  (void)j; (void)worker;
  const int b = i >> 1, half = i & 1;
  const int rlen = g_kp_lin.brows - b * 32 < 32 ? g_kp_lin.brows - b * 32 : 32;
  const int mid = ((rlen + 1) / 2 + 1) & ~1;
  const int r0 = half ? mid : 0, r1 = half ? rlen : (mid < rlen ? mid : rlen);
  if (r0 >= r1) return;
  const int kt = g_kp_lin.pad_in / 32;
  const int nm = g_kp_lin.norm_mode;
  if (nm == 0) {
    km_quant_rows_pad(g_kp_lin.in + b * 32 * g_kp_lin.in_f, g_kp_lin.in_f, g_kp_lin.in_f, g_kp_lin.pad_in,
                      g_kp_lin.engine + b * kt * 16, g_kp_lin.step + b * 32, r0, r1);
    return;
  }
  const int in_stride = (nm == 3) ? (g_kp_lin.in_f * 2) : g_kp_lin.in_f;
  const float *base = g_kp_lin.in + b * 32 * in_stride;
  const V *nw = (const V *)g_kp_lin.norm_w, *nb = (const V *)g_kp_lin.norm_b;
  Curve cv;
  if (nm == 3 || nm == 4) cv = curve_of(g_kp_lin.norm_curve);
  V *eng = g_kp_lin.engine + b * kt * 16, *stp = g_kp_lin.step + b * 32;
  const V sign = SIGN, magic = F(MAGIC);
  V va[24], vb[24];
  for (int r = r0; r < r1; r += 2) {
    V pa = kp_lin_norm_row(base + r * in_stride, kt, nm, nw, nb, &cv, va);
    V pb = (r + 1 < r1) ? kp_lin_norm_row(base + (r + 1) * in_stride, kt, nm, nw, nb, &cv, vb) : F(1e-12f);
    for (int rot = 64; rot >= 4; rot >>= 1) {
      pa = Q6_Vw_vmax_VwVw(pa, Q6_V_vror_VR(pa, rot));
      pb = Q6_Vw_vmax_VwVw(pb, Q6_V_vror_VR(pb, rot));
    }
    stp[r] = mulf(pa, F(1.0f / 32767.0f));
    if (r + 1 < r1) stp[r + 1] = mulf(pb, F(1.0f / 32767.0f));
    const V ia = mulf(reciprocal_vec(pa), F(32767.0f)), ib = mulf(reciprocal_vec(pb), F(32767.0f));
    for (int k = 0; k < kt; k++) {
      V x = maddf(va[k], ia, magic), y = (r + 1 < r1) ? maddf(vb[k], ib, magic) : magic;
      eng[k * 16 + r / 2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(y, x), sign);
    }
  }
}

static inline void kp_lin_store_row(V y, int row, int col0, int out_f, int full_out,
                                    int act, int add_mode, int has_scale, V sc, const Curve *cv) {
  if (act == 1) y = POSITIVE_V(y);
  else if (act == 2) y = subf(POSITIVE_V(y), eval_curve(ABS_V(y), cv));
  if (has_scale && add_mode != 3) y = mulf(y, sc);
  if (add_mode == 1) y = addf(y, *(const HVX_UVector *)(g_kp_lin.add_src + row * out_f + col0));
  else if (add_mode == 3) y = maddf(y, sc, *(const HVX_UVector *)(g_kp_lin.add_src + row * out_f + col0));
  if (full_out || col0 + 32 <= out_f) {
    *(HVX_UVector *)(g_kp_lin.out + row * out_f + col0) = y;
  } else {
    float tmp[32] __attribute__((aligned(128)));
    *(V *)tmp = y;
    float *dst = g_kp_lin.out + row * out_f + col0;
    for (int c = 0; col0 + c < out_f; c++) dst[c] = tmp[c];
  }
}

static void kp_lin_unpack_worker(const DspJob *j, int worker, int job_i) {
  (void)worker;
  const int first = j->band, count = j->tiles, per = j->per, nblk = j->hidden, slot_base = j->n;
  const uint8_t *words = (const uint8_t *)j->p;
  const int brows = g_kp_lin.brows, out_f = g_kp_lin.out_f, pad_out = g_kp_lin.pad_out;
  const int act = g_kp_lin.act, add_mode = g_kp_lin.add_mode, has_scale = g_kp_lin.has_scale;
  const int full_out = (out_f == pad_out);
  Curve cv;
  if (act == 2) cv = curve_of(g_kp_lin.curve);

  const int total_t = count * nblk;
  const int t0 = job_i * per, t1 = (t0 + per < total_t) ? (t0 + per) : total_t;
  for (int ti = t0; ti < t1; ti++) {
    const int n = ti / nblk, b = ti % nblk;
    const int col_tile = first + n, col0 = col_tile * 32;
    const int rlen = brows - b * 32 < 32 ? brows - b * 32 : 32;
    const int slot = (slot_base + ti) & (KM_LIN_RING - 1);
    const uint8_t *set = g_kp_lin.tiles + slot * 6144;
    const uint8_t *tw = words + n * 1024;
    const V *step = g_kp_lin.step + b * 32;
    const V sc = has_scale ? ((const HVX_UVector *)g_kp_lin.scale_vec)[col_tile] : F(1.0f);
    int r = 0;
    for (; r + 1 < rlen; r += 2) {
      V ya, yb;
      km_unpack_pair16(set, tw, step[r], step[r + 1], r >> 1, &ya, &yb);
      kp_lin_store_row(ya, b * 32 + r,     col0, out_f, full_out, act, add_mode, has_scale, sc, &cv);
      kp_lin_store_row(yb, b * 32 + r + 1, col0, out_f, full_out, act, add_mode, has_scale, sc, &cv);
    }
    if (r < rlen) {
      V y = hmx_f32_unpack_row(set, tw, step[r], r, 2);
      kp_lin_store_row(y, b * 32 + r, col0, out_f, full_out, act, add_mode, has_scale, sc, &cv);
    }
    dsp_store_release(&g_kp_busy[slot], 0);
  }
}

__attribute__((noinline, target("no-hvx")))
static void kp_prefetch(KmPref *pf, uint8_t *vtcm, const uint8_t *arena, const KmMatDesc *mats, int mat_id) {
  enum { SLOT = 128 << 10 };
  if (pf->mat_id >= 0) {
    for (int i = 0; i < pf->queued; i++) dma_wait(&pf->dm[i & 15]);
    pf->mat_id = -1;
  }
  const int slots = (mat_id >= M_PDH_CIN0 && mat_id <= M_PDH_OUT_PROJ) ? 4 : 8;
  const int smask = slots - 1;
  const KmMatDesc *m = &mats[mat_id];
  const uint8_t *w_base = arena + m->w_off;
  const uint32_t *w_sizes = (const uint32_t *)(arena + m->sz_off);
  pf->mat_id = mat_id; pf->queued = 0; pf->tail = 0; pf->byte_off = 0; pf->n_chunks = m->n_chunks;
  int lim = m->n_chunks < slots ? m->n_chunks : slots;
  for (int i = 0; i < lim; i++) {
    int qi = pf->queued++;
    volatile DspDmaDesc *d = &pf->dm[qi & 15];
    if (qi == 0) dma_start(d, w_base + pf->byte_off, vtcm + (qi & smask) * SLOT, w_sizes[qi]);
    else dma_chain(pf->tail, d, w_base + pf->byte_off, vtcm + (qi & smask) * SLOT, w_sizes[qi]);
    pf->byte_off += w_sizes[qi];
    pf->tail = (DspDmaDesc *)d;
  }
}

__attribute__((noinline, target("no-hvx")))
static void kp_lin_ex(DspCtx *ctx, KmPref *pf, const uint8_t *arena, const KmMatDesc *mats,
                      int mat_id, int next_id, const float *in, float *out, int rows,
                      int act, const V *curve_vtcm, const float *add_src, const float *scale_vec, int add_mode,
                      int norm_mode, const float *norm_w, const float *norm_b, const V *norm_curve) {
  enum { SLOT = 128 << 10 };
  const int slots = (mat_id >= M_PDH_CIN0 && mat_id <= M_PDH_OUT_PROJ) ? 4 : 8;
  const int smask = slots - 1;
  uint8_t *const vtcm = ctx->vtcm;
  const KmMatDesc *m = &mats[mat_id];
  const uint8_t *w_base = arena + m->w_off;
  const uint32_t *w_sizes = (const uint32_t *)(arena + m->sz_off);
  const int kt = m->pad_in / 32, nt = m->pad_out / 32, planes = m->planes;
  const int per_chunk = SLOT / (kt * 1024 * planes + 1024);
  const int nblk = (rows + 31) / 32;

  V *const engine = (V *)(vtcm + KM_VTCM_LIN_ENG);
  V *const step = (V *)(vtcm + KM_VTCM_LIN_STEP);
  uint8_t *const tiles = vtcm + KM_VTCM_LIN_TILE;

  if (pf->mat_id != mat_id) kp_prefetch(pf, vtcm, arena, mats, mat_id);

  g_kp_lin.in = in; g_kp_lin.out = out; g_kp_lin.add_src = add_src; g_kp_lin.scale_vec = scale_vec;
  g_kp_lin.norm_w = norm_w; g_kp_lin.norm_b = norm_b; g_kp_lin.norm_curve = norm_curve; g_kp_lin.norm_mode = norm_mode;
  g_kp_lin.curve = curve_vtcm; g_kp_lin.engine = engine; g_kp_lin.step = step; g_kp_lin.tiles = tiles;
  g_kp_lin.brows = rows; g_kp_lin.nblk = nblk;
  g_kp_lin.in_f = m->in_f; g_kp_lin.pad_in = m->pad_in; g_kp_lin.out_f = m->out_f; g_kp_lin.pad_out = m->pad_out;
  g_kp_lin.planes = planes; g_kp_lin.act = act; g_kp_lin.add_mode = add_mode; g_kp_lin.has_scale = (scale_vec != 0);

  DspJob jq = {0};
  const int q_jobs = (rows <= 2) ? 1 : (nblk * 2);
  const int q_gid = ctx->post(kp_lin_quant_worker, &jq, q_jobs, 0, 0, 0, -1);
  for (int i = 0; i < KM_LIN_RING; i++) g_kp_busy[i] = 0;
  ctx->finish(q_gid);

  const int per_job = (rows == 1) ? 8 : (rows <= 4 ? 4 : (nblk == 2 ? 2 : 1));
  int chunk_gids[64];
  int used = 0, total_issued = 0, c_idx = 0;

  for (int first = 0; first < nt; first += per_chunk, c_idx++) {
    const int count = nt - first < per_chunk ? nt - first : per_chunk;
    dma_wait(&pf->dm[used & 15]);
    const uint8_t *w_slot = vtcm + (used & smask) * SLOT;
    const uint8_t *words = w_slot + count * kt * 1024 * planes;
    const int total_t = count * nblk;
    const int n_jobs = (total_t + per_job - 1) / per_job;
    const int base = dsp_load_acquire(ctx->tiles_done);
    DspJob ju = {0};
    ju.p = words; ju.band = first; ju.tiles = count; ju.hidden = nblk; ju.per = per_job; ju.n = total_issued;
    chunk_gids[c_idx] = ctx->post(kp_lin_unpack_worker, &ju, n_jobs, 1, base + 1, 1, -1);

    int in_job = 0;
    for (int n = 0; n < count; n++) {
      for (int b = 0; b < nblk; b++) {
        const int slot = total_issued & (KM_LIN_RING - 1);
        while (dsp_load_acquire(&g_kp_busy[slot]) && !dsp_load_acquire(ctx->dead)) ctx->pause();
        uint8_t *set = tiles + slot * 6144;
        hmx_sums16(engine + b * kt * 16, w_slot + n * kt * 2048, set, words + n * 1024, (unsigned)kt * 2048u - 1u, kt * 1024);
        __asm__ volatile("{ syncht }" ::: "memory");
        dsp_store_release(&g_kp_busy[slot], 1);
        total_issued++; in_job++;
        if (in_job == per_job || (n == count - 1 && b == nblk - 1)) {
          dsp_add_release(ctx->tiles_done, 1);
          in_job = 0;
        }
      }
    }
    used++;
    if (pf->queued < pf->n_chunks) {
      if (pf->queued >= slots) ctx->finish(chunk_gids[pf->queued - slots]);
      int qi = pf->queued++;
      volatile DspDmaDesc *d = &pf->dm[qi & 15];
      dma_chain(pf->tail, d, w_base + pf->byte_off, vtcm + (qi & smask) * SLOT, w_sizes[qi]);
      pf->byte_off += w_sizes[qi];
      pf->tail = (DspDmaDesc *)d;
    }
  }
  while (used < pf->queued) { dma_wait(&pf->dm[used & 15]); used++; }
  for (int i = (c_idx > slots ? c_idx - slots : 0); i < c_idx; i++) ctx->finish(chunk_gids[i]);
  pf->mat_id = -1;
  if (next_id >= 0) kp_prefetch(pf, vtcm, arena, mats, next_id);
}

static inline void kp_lin(DspCtx *ctx, KmPref *pf, const uint8_t *arena, const KmMatDesc *mats,
                          int mat_id, int next_id, const float *in, float *out, int rows,
                          int act, const V *curve_vtcm, const float *add_src, const float *scale_vec, int add_mode) {
  kp_lin_ex(ctx, pf, arena, mats, mat_id, next_id, in, out, rows, act, curve_vtcm, add_src, scale_vec, add_mode, 0, 0, 0, 0);
}

/* ***** 16-bit HVX K & V Packers + 4-Buffer Pipelined 16-bit HMX Attention (vtcm + 1024..1992 KiB!) ***** */
static inline void kp_pack_k_tile_i16(const float *K_rows, int row_stride, int nrows,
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
    a_hi[r] = Q6_Vb_vpacko_VhVh(Q6_Vh_vadd_VhVh(q_hi, half), Q6_Vh_vadd_VhVh(q_lo, half));
    a_lo[r] = Q6_Vb_vpacke_VhVh(q_hi, q_lo);
  }
  V *wh_out = (V *)w_tile, *wl_out = (V *)(w_tile + 2048);
  V sum_hi = zero, sum_lo = zero;
  for (int plane = 0; plane < 2; plane++) {
    V *a = (plane == 0) ? a_hi : a_lo, *b = b_tmp;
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

static inline void kp_pack_v_slot_i16(const float *V_rows, int row_stride, int nrows,
                                      uint8_t *dst_t0_hi, uint8_t *dst_t0_lo,
                                      uint8_t *dst_t1_hi, uint8_t *dst_t1_lo, float *slot_meta) {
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

  V *t0_hi = (V *)dst_t0_hi, *t0_lo = (V *)dst_t0_lo, *t1_hi = (V *)dst_t1_hi, *t1_lo = (V *)dst_t1_lo;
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

static inline void kp_write_v_wd16(uint8_t *v_wd, V sh0, V sh1, V sl0, V sl1) {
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

/* VTCM-resident 16-bit PDH context shared across all 3 PDH layers (374.25 KiB in vtcm + 512..887 KiB, 2048B aligned!) */
typedef struct {
  uint8_t k_w[4][9 * 4096];       /* 147456 B (2048B aligned) */
  uint8_t k_wd[4][9 * 1024];      /*  36864 B (2048B aligned) */
  uint8_t v_w[4][4 * 12 * 1024];  /* 196608 B (2048B aligned: 4 planes x 12 slots, 0..8 fixed, 9..10 live, 11 zero!) */
  V       base_s[4][4];           /*   2048 B (sh0, sh1, sl0, sl1 sum of v_m[h][0..8]) */
  float   sv_base[4][16];         /*    256 B (sv for slots 0..8) */
} KmPdhCtxVtcm16; /* 383,232 B (374.25 KiB) in vtcm + 512..887 KiB! */

/* 16-bit TS HeadBuf: 188 KiB x 4 = 752 KiB in vtcm + 1024..1776 KiB (every HMX buffer 2048B aligned!) */
typedef struct {
  uint8_t k_w[9 * 4096];           /*  36864 B (off 0) */
  uint8_t k_wd[10 * 1024];         /*  10240 B (off 36K) */
  uint8_t v_w[4 * 10 * 1024];      /*  40960 B (off 46K, EVEN kt_v <= 10!) */
  uint8_t v_wd[2 * 1024];          /*   2048 B (off 86K) */
  float   live_vm[160];            /*    640 B */
  float   sv_arr[32];              /*    128 B */
  uint8_t _pad_meta[1280];         /*   1280 B -> 2048 B total (off 88K) */
  V       q_eng[32];               /*   4096 B (off 90K) */
  V       q_step[32];              /*   4096 B (off 94K) */
  V       p_eng[10 * 16];          /*  20480 B (off 98K) */
  V       p_step[32];              /*   4096 B (off 118K) */
  uint8_t qk_tiles[9 * 6144];      /*  55296 B (off 122K) */
  uint8_t pv_tiles[2 * 6144];      /*  12288 B (off 176K) */
} KmTsHeadBuf16; /* 192512 B (188 KiB) x 4 = 752 KiB! */

/* 16-bit PDH HeadBuf: 242 KiB x 4 = 968 KiB in vtcm + 1024..1992 KiB (every HMX buffer 2048B aligned!) */
typedef struct {
  uint8_t k_w[2 * 4096];           /*   8192 B (off 0, live slots 9..10) */
  uint8_t k_wd[2 * 1024];          /*   2048 B (off 8K) */
  uint8_t v_wd[2 * 1024];          /*   2048 B (off 10K) */
  float   live_vm[2 * 160];        /*   1280 B */
  float   sv_arr[32];              /*    128 B */
  uint8_t _pad_meta[640];          /*    640 B -> 2048 B total (off 12K) */
  V       q_eng[2 * 32];           /*   8192 B (off 14K) */
  V       q_step[64];              /*   8192 B (off 22K) */
  V       p_eng[2 * 12 * 16];      /*  49152 B (off 30K) */
  V       p_step[64];              /*   8192 B (off 78K) */
  uint8_t qk_tiles[2 * 11 * 6144]; /* 135168 B (off 86K) */
  uint8_t pv_tiles[2 * 2 * 6144];  /*  24576 B (off 218K) */
} KmPdhHeadBuf16; /* 247808 B (242 KiB) x 4 = 968 KiB! */

static struct {
  float *state, *O;
  const float *qkv, *qn_w, *qn_b, *kn_w, *kn_b, *act_bias;
  KmTsHeadBuf16 *ts_hb;
  KmPdhHeadBuf16 *pdh_hb;
  KmPdhCtxVtcm16 *pdh_ctx;
  int slot, layer, mode; /* mode 0=TS tok_k (32 rows), mode 1=TS tok_live (32 rows), mode 2=PDH (33 rows) */
} g_kp_attn;

static inline void kp_norm_quant_q(const float *Q_base, int stride, int nrows,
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

/* TS 32-token prep worker: cached 16-bit K/V already arrived in b via hardware DMA! HVX only patches slot + packs live! */
static void kp_ts_prep_worker(const DspJob *j, int worker, int task) {
  (void)worker;
  const int h = j->n, slot = g_kp_attn.slot, layer = g_kp_attn.layer, mode = g_kp_attn.mode;
  KmTsHeadBuf16 *b = &g_kp_attn.ts_hb[h & 3];
  const float *qkv = g_kp_attn.qkv;
  float *st = g_kp_attn.state;

  uint8_t *kw_cache  = (uint8_t *)(st + KM_OFF_K_W)    + layer * 8 * 8 * 4096;
  uint8_t *kwd_cache = (uint8_t *)(st + KM_OFF_K_WD)   + layer * 8 * 8 * 1024;
  uint8_t *vw_cache  = (uint8_t *)(st + KM_OFF_V_W)    + (layer * 8 + h) * 4 * 8 * 1024;
  float   *vm_cache  = st + KM_OFF_V_META              + (layer * 8 + h) * 8 * 160;
  uint8_t *pkw       = (uint8_t *)(st + KM_OFF_PREP_KW)  + (layer * 8 + h) * 4096;
  uint8_t *pkwd      = (uint8_t *)(st + KM_OFF_PREP_KWD) + (layer * 8 + h) * 1024;
  uint8_t *pvw       = (uint8_t *)(st + KM_OFF_PREP_VW)  + (layer * 8 + h) * 4096;
  float   *pvm       = st + KM_OFF_PREP_VM               + (layer * 8 + h) * 160;

  if (task == 0) {
    V qw0 = ((const HVX_UVector *)g_kp_attn.qn_w)[0], qw1 = ((const HVX_UVector *)g_kp_attn.qn_w)[1];
    V qb0 = ((const HVX_UVector *)g_kp_attn.qn_b)[0], qb1 = ((const HVX_UVector *)g_kp_attn.qn_b)[1];
    kp_norm_quant_q(qkv + h * 64, 1536, 32, 1, qw0, qw1, qb0, qb1, b->q_eng, b->q_step);
    V kw0 = ((const HVX_UVector *)g_kp_attn.kn_w)[0], kw1 = ((const HVX_UVector *)g_kp_attn.kn_w)[1];
    V kb0 = ((const HVX_UVector *)g_kp_attn.kn_b)[0], kb1 = ((const HVX_UVector *)g_kp_attn.kn_b)[1];
    if (mode == 0) {
      kp_pack_k_tile_i16(qkv + 512 + h * 64, 1536, 32, 1, kw0, kw1, kb0, kb1, b->k_w + slot * 4096, b->k_wd + slot * 1024);
      km_copy_v(pkw, b->k_w + slot * 4096, 32);
      km_copy_v(pkwd, b->k_wd + slot * 1024, 8);
    } else {
      km_copy_v(b->k_w + slot * 4096, pkw, 32);
      km_copy_v(b->k_wd + slot * 1024, pkwd, 8);
      km_copy_v(kw_cache + (h * 8 + slot) * 4096, pkw, 32);
      km_copy_v(kwd_cache + (h * 8 + slot) * 1024, pkwd, 8);
      kp_pack_k_tile_i16(qkv + 512 + h * 64, 1536, 32, 1, kw0, kw1, kb0, kb1, b->k_w + 8 * 4096, b->k_wd + 8 * 1024);
    }
  } else {
    const int nt = (mode == 0) ? (slot + 1) : 9;
    const int kt_v = EVEN(nt), v_plane = kt_v * 1024;
    if (mode == 0) {
      uint8_t *d0h = b->v_w + 0 * v_plane + slot * 1024, *d0l = b->v_w + 1 * v_plane + slot * 1024;
      uint8_t *d1h = b->v_w + 2 * v_plane + slot * 1024, *d1l = b->v_w + 3 * v_plane + slot * 1024;
      kp_pack_v_slot_i16(qkv + 1024 + h * 64, 1536, 32, d0h, d0l, d1h, d1l, b->live_vm);
      km_copy_v(pvw + 0, d0h, 8); km_copy_v(pvw + 1024, d0l, 8);
      km_copy_v(pvw + 2048, d1h, 8); km_copy_v(pvw + 3072, d1l, 8);
      km_copy_v(pvm, b->live_vm, 5);
      if (kt_v > nt) {
        for (int pl = 0; pl < 4; pl++) km_zero_v(b->v_w + pl * v_plane + nt * 1024, 8);
      }
      V sh0 = ((const V *)b->live_vm)[0], sh1 = ((const V *)b->live_vm)[1];
      V sl0 = ((const V *)b->live_vm)[2], sl1 = ((const V *)b->live_vm)[3];
      for (int s = 0; s < slot; s++) {
        const V *sm = (const V *)(vm_cache + s * 160);
        sh0 = Q6_Vw_vadd_VwVw(sh0, sm[0]); sh1 = Q6_Vw_vadd_VwVw(sh1, sm[1]);
        sl0 = Q6_Vw_vadd_VwVw(sl0, sm[2]); sl1 = Q6_Vw_vadd_VwVw(sl1, sm[3]);
        b->sv_arr[s] = vm_cache[s * 160 + 128];
      }
      b->sv_arr[slot] = b->live_vm[128];
      kp_write_v_wd16(b->v_wd, sh0, sh1, sl0, sl1);
    } else {
      for (int pl = 0; pl < 4; pl++) {
        km_copy_v(b->v_w + pl * v_plane + slot * 1024, pvw + pl * 1024, 8);
        km_copy_v(vw_cache + pl * 8192 + slot * 1024, pvw + pl * 1024, 8);
      }
      km_copy_v(vm_cache + slot * 160, pvm, 5);
      kp_pack_v_slot_i16(qkv + 1024 + h * 64, 1536, 32,
                         b->v_w + 0 * v_plane + 8 * 1024, b->v_w + 1 * v_plane + 8 * 1024,
                         b->v_w + 2 * v_plane + 8 * 1024, b->v_w + 3 * v_plane + 8 * 1024, b->live_vm);
      for (int pl = 0; pl < 4; pl++) km_zero_v(b->v_w + pl * v_plane + 9 * 1024, 8);
      V sh0 = ((const V *)b->live_vm)[0], sh1 = ((const V *)b->live_vm)[1];
      V sl0 = ((const V *)b->live_vm)[2], sl1 = ((const V *)b->live_vm)[3];
      for (int s = 0; s < 8; s++) {
        const V *sm = (const V *)(vm_cache + s * 160);
        sh0 = Q6_Vw_vadd_VwVw(sh0, sm[0]); sh1 = Q6_Vw_vadd_VwVw(sh1, sm[1]);
        sl0 = Q6_Vw_vadd_VwVw(sl0, sm[2]); sl1 = Q6_Vw_vadd_VwVw(sl1, sm[3]);
        b->sv_arr[s] = vm_cache[s * 160 + 128];
      }
      b->sv_arr[8] = b->live_vm[128];
      kp_write_v_wd16(b->v_wd, sh0, sh1, sl0, sl1);
    }
  }
}

/* Fused 2-row register-only TS softmax + P quantizer (16-bit HMX Q@K^T tiles!) */
static void kp_ts_soft_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int h = j->n, mode = g_kp_attn.mode, nt = (mode == 0) ? (g_kp_attn.slot + 1) : 9;
  const int kt_v = EVEN(nt);
  const int r0 = half * 16, r1 = r0 + 16;
  KmTsHeadBuf16 *b = &g_kp_attn.ts_hb[h & 3];
  const uint8_t *qkt = b->qk_tiles;
  const V *qstep = b->q_step;
  const float *ab = g_kp_attn.act_bias + (mode == 0 ? 0 : (32 * 64 + 32));
  const V zero = Q6_V_vzero(), sign = SIGN, magic = F(MAGIC), z_eng = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(magic, magic), sign);
  V va[10], vb[10];

  for (int r = r0; r < r1; r += 2) {
    const int r2 = r >> 1;
    V sa = qstep[r], sb = qstep[r + 1];
    V mxa = F(-1e30f), mxb = F(-1e30f);
    for (int s = 0; s < nt - 1; s++) {
      V xa, xb;
      km_unpack_pair16(qkt + s * 6144, b->k_wd + s * 1024, sa, sb, r2, &xa, &xb);
      va[s] = xa; vb[s] = xb;
      mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); mxb = Q6_Vsf_vmax_VsfVsf(mxb, xb);
    }
    {
      V xa, xb;
      km_unpack_pair16(qkt + (nt - 1) * 6144, b->k_wd + (nt - 1) * 1024, sa, sb, r2, &xa, &xb);
      xa = addf(xa, *(const HVX_UVector *)(ab + r * 64));
      xb = addf(xb, *(const HVX_UVector *)(ab + (r + 1) * 64));
      va[nt - 1] = xa; vb[nt - 1] = xb;
      mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); mxb = Q6_Vsf_vmax_VsfVsf(mxb, xb);
    }
    mxa = km_hmax_vec(mxa); mxb = km_hmax_vec(mxb);
    V suma = zero, sumb = zero, pa = F(1e-20f), pb = F(1e-20f);
    for (int s = 0; s < nt; s++) {
      V ea = km_expf(subf(va[s], mxa)), eb = km_expf(subf(vb[s], mxb));
      suma = Q6_Vqf32_vadd_Vqf32Vsf(suma, ea); sumb = Q6_Vqf32_vadd_Vqf32Vsf(sumb, eb);
      V sv = F(b->sv_arr[s]);
      V wa = mulf(ea, sv), wb = mulf(eb, sv);
      va[s] = wa; vb[s] = wb;
      pa = Q6_Vsf_vmax_VsfVsf(pa, wa); pb = Q6_Vsf_vmax_VsfVsf(pb, wb);
    }
    V inv_sa = reciprocal_vec(km_hsum_vec(SF(suma))), inv_sb = reciprocal_vec(km_hsum_vec(SF(sumb)));
    pa = km_hmax_vec(pa); pb = km_hmax_vec(pb);
    b->p_step[r]     = mulf(mulf(pa, inv_sa), F(1.0f / 32767.0f));
    b->p_step[r + 1] = mulf(mulf(pb, inv_sb), F(1.0f / 32767.0f));
    V ia = mulf(reciprocal_vec(pa), F(32767.0f)), ib = mulf(reciprocal_vec(pb), F(32767.0f));
    for (int s = 0; s < nt; s++)
      b->p_eng[s * 16 + r2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(maddf(vb[s], ib, magic), maddf(va[s], ia, magic)), sign);
    if (kt_v > nt) b->p_eng[nt * 16 + r2] = z_eng;
  }
}

static void kp_ts_unpack_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int h = j->n, r0 = half * 16, r1 = r0 + 16;
  KmTsHeadBuf16 *b = &g_kp_attn.ts_hb[h & 3];
  for (int n = 0; n < 2; n++) {
    const uint8_t *tw = b->v_wd + n * 1024, *set = b->pv_tiles + n * 6144;
    for (int r = r0; r < r1; r += 2) {
      V ya, yb;
      km_unpack_pair16(set, tw, b->p_step[r], b->p_step[r + 1], r >> 1, &ya, &yb);
      ((V *)(g_kp_attn.O + r * 512 + h * 64))[n] = ya;
      ((V *)(g_kp_attn.O + (r + 1) * 512 + h * 64))[n] = yb;
    }
  }
}

__attribute__((noinline, target("no-hvx")))
static void kp_ts_start_kv_dma(DspDmaDesc *dm, float *state, KmTsHeadBuf16 *b, int layer, int h, int n_slots, int v_plane) {
  if (n_slots <= 0) return;
  const uint8_t *kw  = (const uint8_t *)(state + KM_OFF_K_W)  + (layer * 8 + h) * 8 * 4096;
  const uint8_t *kwd = (const uint8_t *)(state + KM_OFF_K_WD) + (layer * 8 + h) * 8 * 1024;
  const uint8_t *vw  = (const uint8_t *)(state + KM_OFF_V_W)  + (layer * 8 + h) * 4 * 8 * 1024;
  dma_start(&dm[0], kw,             b->k_w,                (uint32_t)(n_slots * 4096));
  dma_chain(&dm[0], &dm[1], kwd,    b->k_wd,               (uint32_t)(n_slots * 1024));
  dma_chain(&dm[1], &dm[2], vw,         b->v_w + 0 * v_plane, (uint32_t)(n_slots * 1024));
  dma_chain(&dm[2], &dm[3], vw + 8192,  b->v_w + 1 * v_plane, (uint32_t)(n_slots * 1024));
  dma_chain(&dm[3], &dm[4], vw + 16384, b->v_w + 2 * v_plane, (uint32_t)(n_slots * 1024));
  dma_chain(&dm[4], &dm[5], vw + 24576, b->v_w + 3 * v_plane, (uint32_t)(n_slots * 1024));
}

__attribute__((noinline, target("no-hvx")))
static void kp_ts_attn(DspCtx *ctx, KmPref *pf, const uint8_t *arena, const KmMatDesc *mats, int next_mat,
                       float *state, const float *qkv, const float *qn_w, const float *qn_b,
                       const float *kn_w, const float *kn_b, const float *act_bias, float *O, int layer, int mode) {
  const int slot = ((const int32_t *)(state + KM_OFF_HDR))[0];
  const int nt = (mode == 0) ? (slot + 1) : 9;
  const int kt_v = EVEN(nt), v_plane = kt_v * 1024;
  const int dma_slots = (mode == 0) ? slot : 8;
  KmTsHeadBuf16 *hb = (KmTsHeadBuf16 *)(ctx->vtcm + KM_VTCM_ATTN_HB);
  g_kp_attn.state = state; g_kp_attn.O = O; g_kp_attn.qkv = qkv;
  g_kp_attn.qn_w = qn_w; g_kp_attn.qn_b = qn_b; g_kp_attn.kn_w = kn_w; g_kp_attn.kn_b = kn_b;
  g_kp_attn.act_bias = act_bias; g_kp_attn.ts_hb = hb; g_kp_attn.slot = slot; g_kp_attn.layer = layer; g_kp_attn.mode = mode;

  /* Ensure any prior weight prefetch completed before using dm0 for KV cache DMA */
  if (pf->mat_id >= 0) {
    for (int i = 0; i < pf->queued; i++) dma_wait(&pf->dm[i & 15]);
    pf->mat_id = -1;
  }

  DspDmaDesc kv_dm[6] __attribute__((aligned(64)));
  int prep_gid[8], soft_gid[8], unp_gid[8];
  for (int i = 0; i < 8; i++) prep_gid[i] = soft_gid[i] = unp_gid[i] = -1;

  if (dma_slots > 0) { kp_ts_start_kv_dma(kv_dm, state, &hb[0], layer, 0, dma_slots, v_plane); dma_wait(&kv_dm[5]); }
  { DspJob jp = {0}; jp.n = 0; prep_gid[0] = ctx->post(kp_ts_prep_worker, &jp, 2, 0, 0, 0, -1); }
  if (dma_slots > 0) kp_ts_start_kv_dma(kv_dm, state, &hb[1], layer, 1, dma_slots, v_plane);
  else if (next_mat >= 0) kp_prefetch(pf, ctx->vtcm, arena, mats, next_mat);

  for (int h = 0; h < 8; h++) {
    if (h + 1 < 8) {
      if (dma_slots > 0) dma_wait(&kv_dm[5]);
      { DspJob jn = {0}; jn.n = h + 1; prep_gid[h + 1] = ctx->post(kp_ts_prep_worker, &jn, 2, 0, 0, 0, -1); }
      if (h + 2 < 8) {
        if (h >= 2) ctx->finish(unp_gid[h - 2]);
        if (dma_slots > 0) kp_ts_start_kv_dma(kv_dm, state, &hb[(h + 2) & 3], layer, h + 2, dma_slots, v_plane);
      } else if (dma_slots > 0 && next_mat >= 0) {
        /* Last head KV DMA finished! Overlap next linear layer (L.proj) prefetch with heads 6 & 7! */
        kp_prefetch(pf, ctx->vtcm, arena, mats, next_mat);
      }
    }
    ctx->finish(prep_gid[h]);
    KmTsHeadBuf16 *b = &hb[h & 3];
    for (int s = 0; s < nt; s++)
      hmx_sums16(b->q_eng, b->k_w + s * 4096, b->qk_tiles + s * 6144, b->k_wd + s * 1024, 2 * 2048u - 1u, 2048);
    __asm__ volatile("{ syncht }" ::: "memory");

    { DspJob js = {0}; js.n = h; soft_gid[h] = ctx->post(kp_ts_soft_worker, &js, 2, 0, 0, 0, -1); }

    if (h > 0) {
      int g = h - 1;
      ctx->finish(soft_gid[g]);
      KmTsHeadBuf16 *bg = &hb[g & 3];
      for (int n = 0; n < 2; n++)
        hmx_sums16(bg->p_eng, bg->v_w + n * 2 * v_plane, bg->pv_tiles + n * 6144, bg->v_wd + n * 1024, (unsigned)kt_v * 2048u - 1u, v_plane);
      __asm__ volatile("{ syncht }" ::: "memory");
      DspJob ju = {0}; ju.n = g;
      unp_gid[g] = ctx->post(kp_ts_unpack_worker, &ju, 2, 0, 0, 0, -1);
    }
  }
  ctx->finish(soft_gid[7]);
  KmTsHeadBuf16 *b7 = &hb[7 & 3];
  for (int n = 0; n < 2; n++)
    hmx_sums16(b7->p_eng, b7->v_w + n * 2 * v_plane, b7->pv_tiles + n * 6144, b7->v_wd + n * 1024, (unsigned)kt_v * 2048u - 1u, v_plane);
  __asm__ volatile("{ syncht }" ::: "memory");
  { DspJob ju7 = {0}; ju7.n = 7; unp_gid[7] = ctx->post(kp_ts_unpack_worker, &ju7, 2, 0, 0, 0, -1); }
  for (int i = 4; i < 8; i++) ctx->finish(unp_gid[i]);
}

/* PDH 16-bit ctx update (32 tokens): mode 0 = tok_k -> prep_pkw/pvw;
   mode 1 = patch slot + pack live slot 8 into BOTH km_state AND VTCM-resident KmPdhCtxVtcm16 (DMA loaded slots 0..7!) */
static void kp_pdh_ctx_worker(const DspJob *j, int worker, int h) {
  (void)worker;
  float *st = (float *)j->x;
  const float *ctx_kv = (const float *)j->p, *kn = (const float *)j->q;
  const int slot = j->n, mode = j->band;
  V kw0 = ((const HVX_UVector *)kn)[0], kw1 = ((const HVX_UVector *)kn)[1], z = Q6_V_vzero();
  uint8_t *skw  = (uint8_t *)(st + KM_OFF_PREP_PKW)  + h * 4096;
  uint8_t *skwd = (uint8_t *)(st + KM_OFF_PREP_PKWD) + h * 1024;
  uint8_t *svw  = (uint8_t *)(st + KM_OFF_PREP_PVW)  + h * 4096;
  float   *svm  = st + KM_OFF_PREP_PVM               + h * 160;
  if (mode == 0) {
    kp_pack_k_tile_i16(ctx_kv + h * 64, 512, 32, 2, kw0, kw1, z, z, skw, skwd);
    kp_pack_v_slot_i16(ctx_kv + 256 + h * 64, 512, 32, svw + 0, svw + 1024, svw + 2048, svw + 3072, svm);
  } else {
    KmPdhCtxVtcm16 *vc = (KmPdhCtxVtcm16 *)j->z;
    uint8_t *pkw  = (uint8_t *)(st + KM_OFF_PDH_K_W)  + h * 9 * 4096;
    uint8_t *pkwd = (uint8_t *)(st + KM_OFF_PDH_K_WD) + h * 9 * 1024;
    uint8_t *pvw  = (uint8_t *)(st + KM_OFF_PDH_V_W)  + h * 4 * 9 * 1024;
    float   *pvm  = st + KM_OFF_PDH_V_M               + h * 9 * 160;
    /* Overwrite slot in both VTCM and km_state from prep_pkw/pvw */
    km_copy_v(vc->k_w[h] + slot * 4096, skw, 32);
    km_copy_v(vc->k_wd[h] + slot * 1024, skwd, 8);
    km_copy_v(pkw + slot * 4096, skw, 32);
    km_copy_v(pkwd + slot * 1024, skwd, 8);
    for (int pl = 0; pl < 4; pl++) {
      km_copy_v(vc->v_w[h] + pl * 12288 + slot * 1024, svw + pl * 1024, 8);
      km_copy_v(pvw + pl * 9216 + slot * 1024, svw + pl * 1024, 8);
    }
    km_copy_v(pvm + slot * 160, svm, 5);
    /* Pack live slot 8 straight into VTCM + pvm[8] and zero slot 11! */
    kp_pack_k_tile_i16(ctx_kv + h * 64, 512, 32, 2, kw0, kw1, z, z, vc->k_w[h] + 8 * 4096, vc->k_wd[h] + 8 * 1024);
    kp_pack_v_slot_i16(ctx_kv + 256 + h * 64, 512, 32,
                       vc->v_w[h] + 0 * 12288 + 8 * 1024, vc->v_w[h] + 1 * 12288 + 8 * 1024,
                       vc->v_w[h] + 2 * 12288 + 8 * 1024, vc->v_w[h] + 3 * 12288 + 8 * 1024, pvm + 8 * 160);
    for (int pl = 0; pl < 4; pl++) km_zero_v(vc->v_w[h] + pl * 12288 + 11 * 1024, 8);
    /* Pre-sum v_m[0..8] ONCE across all 3 PDH layers! */
    V sh0 = z, sh1 = z, sl0 = z, sl1 = z;
    for (int s = 0; s < 9; s++) {
      const V *sm = (const V *)(pvm + s * 160);
      sh0 = Q6_Vw_vadd_VwVw(sh0, sm[0]); sh1 = Q6_Vw_vadd_VwVw(sh1, sm[1]);
      sl0 = Q6_Vw_vadd_VwVw(sl0, sm[2]); sl1 = Q6_Vw_vadd_VwVw(sl1, sm[3]);
      vc->sv_base[h][s] = pvm[s * 160 + 128];
    }
    vc->base_s[h][0] = sh0; vc->base_s[h][1] = sh1;
    vc->base_s[h][2] = sl0; vc->base_s[h][3] = sl1;
  }
}

/* PDH 33-token 16-bit KV attention: ZERO copy of cached slots 0..8 (already in VTCM KmPdhCtxVtcm16)! */
static void kp_pdh_prep_worker(const DspJob *j, int worker, int task) {
  (void)worker;
  const int h = j->n;
  KmPdhHeadBuf16 *b = &g_kp_attn.pdh_hb[h & 3];
  KmPdhCtxVtcm16 *vc = g_kp_attn.pdh_ctx;
  const float *qkv = g_kp_attn.qkv;
  const V z = Q6_V_vzero();
  if (task == 0) {
    V qw0 = ((const HVX_UVector *)g_kp_attn.qn_w)[0], qw1 = ((const HVX_UVector *)g_kp_attn.qn_w)[1];
    kp_norm_quant_q(qkv + h * 64, 768, 32, 2, qw0, qw1, z, z, b->q_eng, b->q_step);
    kp_norm_quant_q(qkv + 32 * 768 + h * 64, 768, 1, 2, qw0, qw1, z, z, b->q_eng + 32, b->q_step + 32);
    V kw0 = ((const HVX_UVector *)g_kp_attn.kn_w)[0], kw1 = ((const HVX_UVector *)g_kp_attn.kn_w)[1];
    kp_pack_k_tile_i16(qkv + 256 + h * 64, 768, 32, 2, kw0, kw1, z, z, b->k_w + 0 * 4096, b->k_wd + 0 * 1024);
    kp_pack_k_tile_i16(qkv + 32 * 768 + 256 + h * 64, 768, 1, 2, kw0, kw1, z, z, b->k_w + 1 * 4096, b->k_wd + 1 * 1024);
  } else {
    kp_pack_v_slot_i16(qkv + 512 + h * 64, 768, 32,
                       vc->v_w[h] + 0 * 12288 + 9 * 1024, vc->v_w[h] + 1 * 12288 + 9 * 1024,
                       vc->v_w[h] + 2 * 12288 + 9 * 1024, vc->v_w[h] + 3 * 12288 + 9 * 1024, b->live_vm);
    kp_pack_v_slot_i16(qkv + 32 * 768 + 512 + h * 64, 768, 1,
                       vc->v_w[h] + 0 * 12288 + 10 * 1024, vc->v_w[h] + 1 * 12288 + 10 * 1024,
                       vc->v_w[h] + 2 * 12288 + 10 * 1024, vc->v_w[h] + 3 * 12288 + 10 * 1024, b->live_vm + 160);
    const V *m0 = (const V *)(b->live_vm), *m1 = (const V *)(b->live_vm + 160);
    V sh0 = Q6_Vw_vadd_VwVw(vc->base_s[h][0], Q6_Vw_vadd_VwVw(m0[0], m1[0]));
    V sh1 = Q6_Vw_vadd_VwVw(vc->base_s[h][1], Q6_Vw_vadd_VwVw(m0[1], m1[1]));
    V sl0 = Q6_Vw_vadd_VwVw(vc->base_s[h][2], Q6_Vw_vadd_VwVw(m0[2], m1[2]));
    V sl1 = Q6_Vw_vadd_VwVw(vc->base_s[h][3], Q6_Vw_vadd_VwVw(m0[3], m1[3]));
    for (int s = 0; s < 9; s++) b->sv_arr[s] = vc->sv_base[h][s];
    b->sv_arr[9] = b->live_vm[128]; b->sv_arr[10] = b->live_vm[160 + 128];
    kp_write_v_wd16(b->v_wd, sh0, sh1, sl0, sl1);
  }
}

/* Fused 2-row register-only PDH softmax + P quantizer (16-bit HMX Q@K^T tiles!) */
static void kp_pdh_soft_worker(const DspJob *j, int worker, int task) {
  (void)worker;
  const int h = j->n;
  KmPdhHeadBuf16 *b = &g_kp_attn.pdh_hb[h & 3];
  const uint8_t *ckwd = g_kp_attn.pdh_ctx->k_wd[h];
  float m10_arr[32] __attribute__((aligned(128)));
  m10_arr[0] = 0.0f; for (int i = 1; i < 32; i++) m10_arr[i] = -1e30f;
  const V mask10 = *(const V *)m10_arr, zero = Q6_V_vzero(), sign = SIGN, magic = F(MAGIC);
  const V z_eng = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(magic, magic), sign);
  V va[11], vb[11];

  const int r0 = task * 16, r1 = r0 + 16;
  for (int r = r0; r < r1; r += 2) {
    const int r2 = r >> 1;
    V sa = b->q_step[r], sb = b->q_step[r + 1];
    V mxa = F(-1e30f), mxb = F(-1e30f);
    for (int s = 0; s < 9; s++) {
      V xa, xb;
      km_unpack_pair16(b->qk_tiles + s * 6144, ckwd + s * 1024, sa, sb, r2, &xa, &xb);
      va[s] = xa; vb[s] = xb;
      mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); mxb = Q6_Vsf_vmax_VsfVsf(mxb, xb);
    }
    {
      V xa, xb;
      km_unpack_pair16(b->qk_tiles + 9 * 6144, b->k_wd + 0 * 1024, sa, sb, r2, &xa, &xb);
      va[9] = xa; vb[9] = xb;
      mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); mxb = Q6_Vsf_vmax_VsfVsf(mxb, xb);
      km_unpack_pair16(b->qk_tiles + 10 * 6144, b->k_wd + 1 * 1024, sa, sb, r2, &xa, &xb);
      xa = addf(xa, mask10); xb = addf(xb, mask10);
      va[10] = xa; vb[10] = xb;
      mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); mxb = Q6_Vsf_vmax_VsfVsf(mxb, xb);
    }
    mxa = km_hmax_vec(mxa); mxb = km_hmax_vec(mxb);
    V suma = zero, sumb = zero, pa = F(1e-20f), pb = F(1e-20f);
    for (int s = 0; s < 11; s++) {
      V ea = km_expf(subf(va[s], mxa)), eb = km_expf(subf(vb[s], mxb));
      suma = Q6_Vqf32_vadd_Vqf32Vsf(suma, ea); sumb = Q6_Vqf32_vadd_Vqf32Vsf(sumb, eb);
      V sv = F(b->sv_arr[s]);
      V wa = mulf(ea, sv), wb = mulf(eb, sv);
      va[s] = wa; vb[s] = wb;
      pa = Q6_Vsf_vmax_VsfVsf(pa, wa); pb = Q6_Vsf_vmax_VsfVsf(pb, wb);
    }
    V inv_sa = reciprocal_vec(km_hsum_vec(SF(suma))), inv_sb = reciprocal_vec(km_hsum_vec(SF(sumb)));
    pa = km_hmax_vec(pa); pb = km_hmax_vec(pb);
    b->p_step[r]     = mulf(mulf(pa, inv_sa), F(1.0f / 32767.0f));
    b->p_step[r + 1] = mulf(mulf(pb, inv_sb), F(1.0f / 32767.0f));
    V ia = mulf(reciprocal_vec(pa), F(32767.0f)), ib = mulf(reciprocal_vec(pb), F(32767.0f));
    for (int s = 0; s < 11; s++)
      b->p_eng[s * 16 + r2] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(maddf(vb[s], ib, magic), maddf(va[s], ia, magic)), sign);
    b->p_eng[11 * 16 + r2] = z_eng;
  }
  if (task == 1) {
    const uint8_t *qkt1 = b->qk_tiles + 11 * 6144;
    V sa = b->q_step[32], mxa = F(-1e30f);
    for (int s = 0; s < 9; s++) { V xa = hmx_f32_unpack_row(qkt1 + s * 6144, ckwd + s * 1024, sa, 0, 2); va[s] = xa; mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); }
    { V xa = hmx_f32_unpack_row(qkt1 + 9 * 6144, b->k_wd + 0 * 1024, sa, 0, 2); va[9] = xa; mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); }
    { V xa = addf(hmx_f32_unpack_row(qkt1 + 10 * 6144, b->k_wd + 1 * 1024, sa, 0, 2), mask10); va[10] = xa; mxa = Q6_Vsf_vmax_VsfVsf(mxa, xa); }
    mxa = km_hmax_vec(mxa);
    V suma = zero, pa = F(1e-20f);
    for (int s = 0; s < 11; s++) {
      V ea = km_expf(subf(va[s], mxa));
      suma = Q6_Vqf32_vadd_Vqf32Vsf(suma, ea);
      V wa = mulf(ea, F(b->sv_arr[s]));
      va[s] = wa; pa = Q6_Vsf_vmax_VsfVsf(pa, wa);
    }
    V inv_sa = reciprocal_vec(km_hsum_vec(SF(suma)));
    pa = km_hmax_vec(pa);
    b->p_step[32] = mulf(mulf(pa, inv_sa), F(1.0f / 32767.0f));
    V ia = mulf(reciprocal_vec(pa), F(32767.0f));
    V *pe1 = b->p_eng + 12 * 16;
    for (int s = 0; s < 11; s++) pe1[s * 16] = Q6_V_vxor_VV(Q6_Vh_vshuffe_VhVh(magic, maddf(va[s], ia, magic)), sign);
    pe1[11 * 16] = z_eng;
  }
}

static void kp_pdh_unpack_worker(const DspJob *j, int worker, int task) {
  (void)worker;
  const int h = j->n, r0 = task * 16, r1 = r0 + 16;
  KmPdhHeadBuf16 *b = &g_kp_attn.pdh_hb[h & 3];
  for (int n = 0; n < 2; n++) {
    const uint8_t *tw = b->v_wd + n * 1024, *set = b->pv_tiles + n * 6144;
    for (int r = r0; r < r1; r += 2) {
      V ya, yb;
      km_unpack_pair16(set, tw, b->p_step[r], b->p_step[r + 1], r >> 1, &ya, &yb);
      ((V *)(g_kp_attn.O + r * 256 + h * 64))[n] = ya;
      ((V *)(g_kp_attn.O + (r + 1) * 256 + h * 64))[n] = yb;
    }
    if (task == 1)
      ((V *)(g_kp_attn.O + 32 * 256 + h * 64))[n] = hmx_f32_unpack_row(b->pv_tiles + (2 + n) * 6144, tw, b->p_step[32], 0, 2);
  }
}

__attribute__((noinline, target("no-hvx")))
static void kp_pdh_attn(DspCtx *ctx, KmPref *pf, const uint8_t *arena, const KmMatDesc *mats, int next_mat,
                        const float *state, const float *pqkv, const float *qn, const float *kn, float *O) {
  KmPdhHeadBuf16 *hb = (KmPdhHeadBuf16 *)(ctx->vtcm + KM_VTCM_ATTN_HB);
  KmPdhCtxVtcm16 *vc = (KmPdhCtxVtcm16 *)(ctx->vtcm + KM_VTCM_PDH_CTX);
  g_kp_attn.state = (float *)state; g_kp_attn.O = O; g_kp_attn.qkv = pqkv;
  g_kp_attn.qn_w = qn; g_kp_attn.kn_w = kn; g_kp_attn.pdh_hb = hb; g_kp_attn.pdh_ctx = vc; g_kp_attn.mode = 2;

  if (next_mat >= 0 && pf->mat_id != next_mat) kp_prefetch(pf, ctx->vtcm, arena, mats, next_mat);

  int prep_gid[4], soft_gid[4], unp_gid[4];
  for (int i = 0; i < 4; i++) prep_gid[i] = soft_gid[i] = unp_gid[i] = -1;
  { DspJob jp = {0}; jp.n = 0; prep_gid[0] = ctx->post(kp_pdh_prep_worker, &jp, 2, 0, 0, 0, -1); }

  for (int h = 0; h < 4; h++) {
    if (h + 1 < 4) { DspJob jn = {0}; jn.n = h + 1; prep_gid[h + 1] = ctx->post(kp_pdh_prep_worker, &jn, 2, 0, 0, 0, -1); }
    ctx->finish(prep_gid[h]);
    KmPdhHeadBuf16 *b = &hb[h & 3];
    for (int blk = 0; blk < 2; blk++) {
      for (int s = 0; s < 9; s++)
        hmx_sums16(b->q_eng + blk * 32, vc->k_w[h] + s * 4096, b->qk_tiles + (blk * 11 + s) * 6144, vc->k_wd[h] + s * 1024, 2 * 2048u - 1u, 2048);
      hmx_sums16(b->q_eng + blk * 32, b->k_w + 0 * 4096, b->qk_tiles + (blk * 11 + 9) * 6144, b->k_wd + 0 * 1024, 2 * 2048u - 1u, 2048);
      hmx_sums16(b->q_eng + blk * 32, b->k_w + 1 * 4096, b->qk_tiles + (blk * 11 + 10) * 6144, b->k_wd + 1 * 1024, 2 * 2048u - 1u, 2048);
    }
    __asm__ volatile("{ syncht }" ::: "memory");
    { DspJob js = {0}; js.n = h; soft_gid[h] = ctx->post(kp_pdh_soft_worker, &js, 2, 0, 0, 0, -1); }
    if (h > 0) {
      int g = h - 1;
      ctx->finish(soft_gid[g]);
      KmPdhHeadBuf16 *bg = &hb[g & 3];
      for (int blk = 0; blk < 2; blk++)
        for (int n = 0; n < 2; n++)
          hmx_sums16(bg->p_eng + blk * 12 * 16, vc->v_w[g] + n * 24576, bg->pv_tiles + (blk * 2 + n) * 6144, bg->v_wd + n * 1024, 12u * 2048u - 1u, 12288);
      __asm__ volatile("{ syncht }" ::: "memory");
      DspJob ju = {0}; ju.n = g;
      unp_gid[g] = ctx->post(kp_pdh_unpack_worker, &ju, 2, 0, 0, 0, -1);
    }
  }
  ctx->finish(soft_gid[3]);
  KmPdhHeadBuf16 *b3 = &hb[3 & 3];
  for (int blk = 0; blk < 2; blk++)
    for (int n = 0; n < 2; n++)
      hmx_sums16(b3->p_eng + blk * 12 * 16, vc->v_w[3] + n * 24576, b3->pv_tiles + (blk * 2 + n) * 6144, b3->v_wd + n * 1024, 12u * 2048u - 1u, 12288);
  __asm__ volatile("{ syncht }" ::: "memory");
  { DspJob ju3 = {0}; ju3.n = 3; unp_gid[3] = ctx->post(kp_pdh_unpack_worker, &ju3, 2, 0, 0, 0, -1); }
  for (int i = 0; i < 4; i++) ctx->finish(unp_gid[i]);
}

/* ***** Inline 2xHVX Helpers called inside km_policy_run & km_prepare_next_run ***** */
static void kp_mean_cols_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int rows = j->sites, nv = j->tiles, v0 = half * (nv / 2), v1 = v0 + (nv / 2);
  const V *x = (const V *)j->x; V *out = (V *)j->z;
  const V inv_r = F(1.0f / (float)rows);
  for (int v = v0; v < v1; v++) {
    V s = Q6_V_vzero();
    for (int r = 0; r < rows; r++) s = Q6_Vqf32_vadd_Vqf32Vsf(s, x[r * nv + v]);
    out[v] = mulf(SF(s), inv_r);
  }
}

static void kp_se_sig_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int v0 = half * 16, v1 = v0 + 16;
  const V *in = (const V *)j->x; V *out = (V *)j->z;
  for (int v = v0; v < v1; v++) out[v] = km_sigmoid_v(in[v]);
}

static void kp_se_mul_gelu_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int r0 = half * 16, r1 = r0 + 16;
  const V *fc = (const V *)j->x, *sg = (const V *)j->p; V *out = (V *)j->z;
  const Curve cv = curve_of((const V *)j->q);
  for (int r = r0; r < r1; r++) {
    const V *fr = fc + r * 32; V *or_ = out + r * 32;
    for (int v = 0; v < 32; v++) { V y = mulf(fr[v], sg[v]); or_[v] = subf(POSITIVE_V(y), eval_curve(ABS_V(y), &cv)); }
  }
}

static void kp_tok32_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int t0 = half * 16, t1 = t0 + 16;
  const V *base_f = (const V *)j->x, *spos = (const V *)j->p, *add_v = (const V *)j->q;
  V *out = (V *)j->z;
  for (int t = t0; t < t1; t++)
    for (int v = 0; v < 16; v++) out[t * 16 + v] = addf(addf(base_f[t * 16 + v], spos[t * 16 + v]), add_v[v]);
}

static void kp_sum5_v16_worker(const DspJob *j, int worker, int i) {
  (void)worker; (void)i;
  const V **ptrs = (const V **)j->p;
  V *dst = (V *)j->z;
  for (int v = 0; v < 16; v++)
    dst[v] = addf(addf(ptrs[0][v], ptrs[1][v]), addf(addf(ptrs[2][v], ptrs[3][v]), ptrs[4][v]));
}

static void kp_copy_v_worker(const DspJob *j, int worker, int half) {
  (void)worker;
  const int nv = j->sites, v0 = (nv <= 16) ? 0 : (half * nv / 2), v1 = (nv <= 16) ? nv : ((half + 1) * nv / 2);
  km_copy_v((V *)j->z + v0, (const V *)j->x + v0, v1 - v0);
}

static struct {
  const float *plan_init, *mean495, *inv_std495, *mask495, *freqs, *expand1;
  float *p0_out, *feat_out;
} g_kp_pe;

static void kp_pdh_embed_worker(const DspJob *j, int worker, int half) {
  (void)j; (void)worker;
  const int r0 = half == 0 ? 0 : 17, r1 = half == 0 ? 17 : 33;
  const float *pi = g_kp_pe.plan_init, *mn = g_kp_pe.mean495, *is = g_kp_pe.inv_std495;
  const float *mk = g_kp_pe.mask495, *fr = g_kp_pe.freqs, *ex = g_kp_pe.expand1;
  float *p0 = g_kp_pe.p0_out;
  for (int r = r0; r < r1; r++) {
    float *dst = g_kp_pe.feat_out + r * 383;
    float ang[128] __attribute__((aligned(128)));
    for (int c = 0; c < 15; c++) {
      int idx = r * 15 + c;
      float pv = (pi[idx] - mn[idx]) * is[idx];
      p0[idx] = pv;
      float v = pv * mk[idx];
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

static struct {
  const float *p0, *delta, *mask495, *std495, *mean495, *pa_nw, *pa_nb;
  float *plan_495, *pa_ln;
} g_kp_pf;

static void kp_pdh_finish_worker(const DspJob *j, int worker, int i) {
  (void)worker; (void)i;
  float pn[495];
  float sum = 0.0f;
  const float *p0 = g_kp_pf.p0, *dl = g_kp_pf.delta, *mk = g_kp_pf.mask495;
  const float *sd = g_kp_pf.std495, *mn = g_kp_pf.mean495;
  float *p495 = g_kp_pf.plan_495;
  for (int idx = 0; idx < 495; idx++) {
    float v = (p0[idx] + dl[idx]) * mk[idx];
    pn[idx] = v;
    p495[idx] = v * sd[idx] + mn[idx];
    sum += v;
  }
  float mu = sum * (1.0f / 495.0f), vv = 0.0f;
  for (int k = 0; k < 495; k++) { float d = pn[k] - mu; vv += d * d; }
  float rsd = 1.0f / ((DspCtx *)j->p)->sqrtf_fn(vv * (1.0f / 495.0f) + 1e-5f);
  const float *nw = g_kp_pf.pa_nw, *nb = g_kp_pf.pa_nb;
  float *out = g_kp_pf.pa_ln;
  for (int k = 0; k < 495; k++) out[k] = (pn[k] - mu) * rsd * nw[k] + nb[k];
}

static void kp_state_reset_worker(const DspJob *j, int worker, int i) {
  (void)worker; (void)i;
  float *state = (float *)j->x;
  km_zero_v(state, (KM_OFF_WORK) / 32);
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

__attribute__((noinline, target("no-hvx")))
static void kp_mlp_gelu(DspCtx *ctx, KmPref *pf, const uint8_t *arena, const KmPolicyMeta *meta,
                        const V *gelu_t, float *x, float *tmp_h, int rows,
                        int v_w, int v_b, int m_fc, int m_proj, int next_after) {
  kp_lin_ex(ctx, pf, arena, meta->mats, m_fc, m_proj, x, tmp_h, rows, 2, gelu_t, 0, 0, 0,
            1, (const float *)(arena + meta->vecs[v_w]), (const float *)(arena + meta->vecs[v_b]), 0);
  kp_lin(ctx, pf, arena, meta->mats, m_proj, next_after, tmp_h, x, rows, 0, 0, x, 0, 1);
}

/* Shared 32-token tok_k runner (called by BOTH km_prepare_next_run AND km_policy_run fallback -> 100% bit-exact!) */
__attribute__((noinline, target("no-hvx")))
static void kp_run_tok_k(DspCtx *ctx, KmPref *pf, float *state, const uint8_t *arena, const KmPolicyMeta *meta,
                         const V *gelu_t, const V *silu_c, const float *act_bias,
                         const float *hist_feat, const float *hist_mn, const float *d_k, const float *tr_emb, const float *at_emb,
                         int slot, int next_after_pdh, float *work) {
  float *x      = work + 0;              /* 32 * 512 = 16384 */
  float *qkv    = work + 16384;          /* 32 * 1536 = 49152 */
  float *attn_o = work + 65536;          /* 32 * 512 = 16384 */
  float *mh     = work + 98304;          /* 32 * 1024 = 32768 */
  float *small  = work + 131072;
  float *d_h = small, *d_e = small + 512, *mn_h = small + 1536, *mn_e = small + 2048, *add_v = small + 2560;

  kp_lin(ctx, pf, arena, meta->mats, M_TS_DES0, M_TS_DES2, d_k, d_h, 1, 2, silu_c, 0, 0, 0);
  kp_lin(ctx, pf, arena, meta->mats, M_TS_DES2, M_TS_NAV1, d_h, d_e, 1, 0, 0, 0, 0, 0);
  kp_lin_ex(ctx, pf, arena, meta->mats, M_TS_NAV1, M_TS_NAV3, hist_mn, mn_h, 1, 2, silu_c, 0, 0, 0,
            1, (const float *)(arena + meta->vecs[V_TS_NAVN_W]), (const float *)(arena + meta->vecs[V_TS_NAVN_B]), 0);
  kp_lin(ctx, pf, arena, meta->mats, M_TS_NAV3, M_TS_L0_QKV, mn_h, mn_e, 1, 0, 0, 0, 0, 0);

  const float *ptrs[5] = { (const float *)(arena + meta->vecs[V_TS_TPOS_H]) + slot * 512, d_e, tr_emb, at_emb, mn_e };
  DspJob js = {0}; js.p = ptrs; js.z = add_v;
  ctx->finish(ctx->post(kp_sum5_v16_worker, &js, 1, 0, 0, 0, -1));
  DspJob jt = {0}; jt.x = (void *)hist_feat; jt.p = arena + meta->vecs[V_TS_SPOS]; jt.q = add_v; jt.z = x;
  ctx->finish(ctx->post(kp_tok32_worker, &jt, 2, 0, 0, 0, -1));

  for (int i = 0; i < 4; i++) {
    int vb = V_TS_L0_BASE + i * 8, mb = M_TS_L0_QKV + i * 4;
    int next_after = (i < 3) ? (mb + 4) : M_PDH_CTX_KV;
    kp_lin_ex(ctx, pf, arena, meta->mats, mb + 0, -1, x, qkv, 32, 0, 0, 0, 0, 0,
              1, (const float *)(arena + meta->vecs[vb + 0]), (const float *)(arena + meta->vecs[vb + 1]), 0);
    kp_ts_attn(ctx, pf, arena, meta->mats, mb + 1, state, qkv,
               (const float *)(arena + meta->vecs[vb + 2]), (const float *)(arena + meta->vecs[vb + 3]),
               (const float *)(arena + meta->vecs[vb + 4]), (const float *)(arena + meta->vecs[vb + 5]),
               act_bias, attn_o, i, 0);
    kp_lin(ctx, pf, arena, meta->mats, mb + 1, mb + 2, attn_o, x, 32, 0, 0, x, 0, 1);
    kp_lin_ex(ctx, pf, arena, meta->mats, mb + 2, mb + 3, x, mh, 32, 2, gelu_t, 0, 0, 0,
              1, (const float *)(arena + meta->vecs[vb + 6]), (const float *)(arena + meta->vecs[vb + 7]), 0);
    kp_lin(ctx, pf, arena, meta->mats, mb + 3, next_after, mh, x, 32, 0, 0, x, 0, 1);
  }
  /* PDH ctx_kv for tok_k (32 tokens) -> prep_pkw/pvw! */
  kp_lin_ex(ctx, pf, arena, meta->mats, M_PDH_CTX_KV, next_after_pdh, x, qkv, 32, 0, 0, 0, 0, 0,
            2, (const float *)(arena + meta->vecs[V_PDH_CTX_N]), 0, 0);
  DspJob jc = {0}; jc.x = state; jc.p = qkv; jc.q = arena + meta->vecs[V_PDH_CTX_KN]; jc.n = slot; jc.band = 0;
  ctx->finish(ctx->post(kp_pdh_ctx_worker, &jc, 4, 0, 0, 0, -1));
}

/* ***** Entry 1: Inter-frame prepare_next() (~2 ms background!) ***** */
__attribute__((noinline, target("no-hvx")))
static void km_prepare_next_run(DspCtx *ctx, float *state, const uint8_t *arena, const KmPolicyMeta *meta) {
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  const int slot = hdr[0], fq_head = hdr[1];
  const int phys = (fq_head + 2 + 4 * slot) & 31;
  float *pctrl = state + KM_OFF_PREP_CTRL;
  const float *last_tr = pctrl + 204, *last_at = pctrl + 206;

  /* Load 3 curves + act_bias into VTCM once */
  V *gelu_e = (V *)(ctx->vtcm + KM_VTCM_CURVES);
  V *gelu_t = gelu_e + 4, *silu_c = gelu_e + 8;
  float *act_bias = (float *)(ctx->vtcm + KM_VTCM_ACT_BIAS);
  dma_to_vtcm(arena + meta->vecs[V_GELU_ERF], gelu_e, 512);
  dma_to_vtcm(arena + meta->vecs[V_GELU_TANH], gelu_t, 512);
  dma_to_vtcm(arena + meta->vecs[V_SILU], silu_c, 512);
  dma_to_vtcm(arena + meta->vecs[V_TS_ACT_BIAS], act_bias, 64 * 64 * 4);

  /* Predict d_k assuming next frame's desire == 0 (without mutating desire_q!) */
  const float *dq = state + KM_OFF_DESIRE;
  const int32_t *didx = (const int32_t *)(arena + meta->vecs[V_TS_DESIRE_IDX]);
  float *work = state + KM_OFF_WORK;
  float *d33 = work + 200000;
  for (int g = 0; g < 33; g++) {
    for (int k = 0; k < 8; k++) {
      float m = -1e30f;
      for (int u = 0; u < 4; u++) {
        int idx = g * 4 + u;
        float v = (idx < 131) ? dq[(idx + 1) * 8 + k] : 0.0f;
        if (v > m) m = v;
      }
      d33[g * 8 + k] = m;
    }
  }
  float *prep_dk = pctrl;
  for (int p = 0; p < 25; p++) {
    int ik = didx[slot * 25 + p];
    for (int k = 0; k < 8; k++) prep_dk[p * 8 + k] = d33[ik * 8 + k];
  }
  pctrl[200] = last_tr[0]; pctrl[201] = last_tr[1];
  pctrl[202] = last_at[0]; pctrl[203] = last_at[1];

  KmPref pf; pf.mat_id = -1;
  float *tr_h = work + 180000, *at_h = work + 180512;
  float *tr_e = state + KM_OFF_PREP_TR, *at_e = state + KM_OFF_PREP_AT;
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_TR0, M_TS_TR2, pctrl + 200, tr_h, 1, 2, silu_c, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_TR2, M_TS_AT0, tr_h, tr_e, 1, 0, 0, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_AT0, M_TS_AT2, pctrl + 202, at_h, 1, 2, silu_c, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_AT2, M_TS_DES0, at_h, at_e, 1, 0, 0, 0, 0, 0);

  kp_run_tok_k(ctx, &pf, state, arena, meta, gelu_t, silu_c, act_bias,
               state + KM_OFF_FEAT + phys * 16384, state + KM_OFF_MN + phys * 128,
               prep_dk, tr_e, at_e, slot, -1, work);
  hdr[3] = 1; hdr[4] = slot; hdr[5] = fq_head;
}

/* ***** Entry 2: Single Fused Streaming Policy Run (~4.5 ms with prepare_next!) ***** */
__attribute__((noinline, target("no-hvx")))
static void km_policy_run(DspCtx *ctx, float *out_2196, float *state, const float *fc32, const float *hm_1024,
                          const float *controls, const float *navigation, const uint8_t *arena, const KmPolicyMeta *meta) {
  /* Load 3 curves + act_bias into VTCM once */
  V *gelu_e = (V *)(ctx->vtcm + KM_VTCM_CURVES);
  V *gelu_t = gelu_e + 4, *silu_c = gelu_e + 8;
  float *act_bias = (float *)(ctx->vtcm + KM_VTCM_ACT_BIAS);
  dma_to_vtcm(arena + meta->vecs[V_GELU_ERF], gelu_e, 512);
  dma_to_vtcm(arena + meta->vecs[V_GELU_TANH], gelu_t, 512);
  dma_to_vtcm(arena + meta->vecs[V_SILU], silu_c, 512);
  dma_to_vtcm(arena + meta->vecs[V_TS_ACT_BIAS], act_bias, 64 * 64 * 4);

  KmPref pf; pf.mat_id = -1;
  float *work = state + KM_OFF_WORK; /* 262,144 f32 (1.0 MiB L2-hot workspace) */
  /* Non-overlapping region assignments: kp_run_tok_k uses work[0..134144], strictly below hist_feat/feat/S! */
  float *vh        = work + 0;       /* 32*1024 = 32768 (dead after step 1) */
  float *vis       = work + 32768;   /* 32*512  = 16384 (dead after step 3) */
  float *x         = work + 49152;   /* 32*512  = 16384 (tok_live, step 8+) */
  float *qkv       = work + 65536;   /* 33*1536 = 50688 (reused for mh, pfc, ctx_kv) */
  float *attn_o    = work + 116224;  /* 33*768  = 25344 (reused for cin) */
  float *hist_feat = work + 158464;  /* 32*512  = 16384 (only used if !fast) */
  float *feat      = work + 174848;  /* 32*512  = 16384 (live steps 3..8, safe from kp_run_tok_k!) */
  float *S         = work + 191232;  /* ~70K floats for small 1D vectors & outputs */
  float *se_mean   = S + 0;          /* 1024 */
  float *se1       = S + 1024;       /* 64 */
  float *se_logits = S + 1152;       /* 1024 */
  float *pm        = S + 2176;       /* 512 */
  float *px        = S + 2688;       /* 512 */
  float *pp_fused  = S + 3200;       /* 928 */
  float *pose      = S + 4224;       /* 32 */
  float *map_feat  = S + 4352;       /* 64 */
  float *nav_h     = S + 4480;       /* 64 */
  float *nav_feat  = S + 4608;       /* 64 */
  float *s_last    = S + 4736;       /* 512 */
  float *plan_init = S + 5248;       /* 992 */
  float *lead      = S + 6272;       /* 160 */
  float *lead_prob = S + 6528;       /* 32 */
  float *desire_st = S + 6656;       /* 32 */
  float *action    = S + 6784;       /* 32 */
  float *tr_emb_b  = S + 6912;       /* 512 */
  float *at_emb_b  = S + 7424;       /* 512 */
  float *d_emb     = S + 7936;       /* 512 */
  float *mn_emb    = S + 8448;       /* 512 */
  float *tmp_h     = S + 9984;       /* 1024 */
  float *add_v     = S + 11008;      /* 512 */
  float *hist_mn   = S + 11520;      /* 128 */
  float *live_mn   = S + 11648;      /* 128 */
  float *d_k       = S + 11776;      /* 256 */
  float *d_live    = S + 12032;      /* 256 */
  float *p0        = S + 12288;      /* 512 */
  float *plan_495  = S + 12800;      /* 512 */
  float *pa_ln     = S + 13312;      /* 512 */
  float *feat_in   = S + 14080;      /* 33*384 = 12672 */
  float *px_d      = S + 27648;      /* 33*256 = 8448 */
  float *delta     = S + 36864;      /* 33*32  = 1056 */

  /* 1. Vision head: SE + GeLU(erf) + head.fc -> vis[32, 512] */
  kp_prefetch(&pf, ctx->vtcm, arena, meta->mats, M_VH_SE1);
  { DspJob j = {0}; j.x = (void *)fc32; j.z = se_mean; j.sites = 32; j.tiles = 32; ctx->finish(ctx->post(kp_mean_cols_worker, &j, 2, 0, 0, 0, -1)); }
  kp_lin(ctx, &pf, arena, meta->mats, M_VH_SE1, M_VH_SE2, se_mean, se1, 1, 1, 0, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_VH_SE2, M_VH_HEAD, se1, se_logits, 1, 0, 0, 0, 0, 0);
  {
    void *sg = ctx->vtcm + KM_VTCM_SG;
    DspJob j1 = {0}; j1.x = se_logits; j1.z = sg; ctx->finish(ctx->post(kp_se_sig_worker, &j1, 2, 0, 0, 0, -1));
    DspJob j2 = {0}; j2.x = (void *)fc32; j2.p = sg; j2.q = gelu_e; j2.z = vh; ctx->finish(ctx->post(kp_se_mul_gelu_worker, &j2, 2, 0, 0, 0, -1));
  }
  kp_lin(ctx, &pf, arena, meta->mats, M_VH_HEAD, M_PP_M1_FC, vh, vis, 32, 0, 0, 0, 0, 0);

  /* 2. Point policy -> pp_fused, pose */
  { DspJob j = {0}; j.x = vis; j.z = pm; j.sites = 32; j.tiles = 16; ctx->finish(ctx->post(kp_mean_cols_worker, &j, 2, 0, 0, 0, -1)); }
  { DspJob j = {0}; j.x = pm; j.z = px; j.sites = 16; ctx->finish(ctx->post(kp_copy_v_worker, &j, 1, 0, 0, 0, -1)); }
  kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, px, tmp_h, 1, V_PP_M1_W, V_PP_M1_B, M_PP_M1_FC, M_PP_M1_PROJ, M_PP_M2_FC);
  kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, px, tmp_h, 1, V_PP_M2_W, V_PP_M2_B, M_PP_M2_FC, M_PP_M2_PROJ, M_PP_FUSED);
  kp_lin(ctx, &pf, arena, meta->mats, M_PP_FUSED, M_PP_POSE_FC, px, pp_fused, 1, 0, 0, 0, 0, 0);
  { DspJob j = {0}; j.x = px; j.z = pm; j.sites = 16; ctx->finish(ctx->post(kp_copy_v_worker, &j, 1, 0, 0, 0, -1)); }
  kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, pm, tmp_h, 1, V_PP_POSE_W, V_PP_POSE_B, M_PP_POSE_FC, M_PP_POSE_PROJ, M_PP_POSE_FIN);
  kp_lin(ctx, &pf, arena, meta->mats, M_PP_POSE_FIN, M_TS_M1_FC, pm, pose, 1, 0, 0, 0, (const float *)(arena + meta->vecs[V_PP_POSE_SC]), 0);

  /* 3. Spatial MLP1/MLP2 -> feat[32, 512] */
  { DspJob j = {0}; j.x = vis; j.z = feat; j.sites = 512; ctx->finish(ctx->post(kp_copy_v_worker, &j, 2, 0, 0, 0, -1)); }
  kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, feat, qkv, 32, V_TS_M1_W, V_TS_M1_B, M_TS_M1_FC, M_TS_M1_PROJ, M_TS_M2_FC);
  kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, feat, qkv, 32, V_TS_M2_W, V_TS_M2_B, M_TS_M2_FC, M_TS_M2_PROJ, M_MAP_PROJ);

  /* 4. Map projection & Navigation encoder (prefetch M_TS_DES0 for 99%+ fast-path hit!) */
  kp_lin(ctx, &pf, arena, meta->mats, M_MAP_PROJ, M_NAV_FC0, hm_1024, map_feat, 1, 0, 0, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_NAV_FC0, M_NAV_FC1, navigation, nav_h, 1, 2, silu_c, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_NAV_FC1, M_TS_DES0, nav_h, nav_feat, 1, 0, 0, 0, 0, 0);

  /* 5. State ring-buffer update + desire window + check prepare_next() fast-path match! */
  int32_t *hdr = (int32_t *)(state + KM_OFF_HDR);
  const int slot = hdr[0], fq_head = hdr[1];
  const int phys = (fq_head + 2 + 4 * slot) & 31;
  float *dq = state + KM_OFF_DESIRE;
  for (int i = 0; i < 131 * 8; i++) dq[i] = dq[i + 8];
  for (int k = 0; k < 8; k++) dq[131 * 8 + k] = controls[k];
  float *d33 = S + 38000;
  for (int g = 0; g < 33; g++) {
    for (int k = 0; k < 8; k++) {
      float m = dq[(g * 4 + 0) * 8 + k];
      for (int u = 1; u < 4; u++) { float v = dq[(g * 4 + u) * 8 + k]; if (v > m) m = v; }
      d33[g * 8 + k] = m;
    }
  }
  const int32_t *didx = (const int32_t *)(arena + meta->vecs[V_TS_DESIRE_IDX]);
  for (int p = 0; p < 25; p++) {
    int ik = didx[slot * 25 + p], il = didx[8 * 25 + p];
    for (int k = 0; k < 8; k++) { d_k[p * 8 + k] = d33[ik * 8 + k]; d_live[p * 8 + k] = d33[il * 8 + k]; }
  }

  float *pctrl = state + KM_OFF_PREP_CTRL;
  int fast = (hdr[3] == 1 && hdr[4] == slot && hdr[5] == fq_head);
  if (fast) {
    if (controls[8] != pctrl[200] || controls[9] != pctrl[201] || controls[10] != pctrl[202] || controls[11] != pctrl[203]) fast = 0;
    for (int i = 0; fast && i < 200; i++) if (d_k[i] != pctrl[i]) fast = 0;
  }
  hdr[3] = 0;
  pctrl[204] = controls[8]; pctrl[205] = controls[9];
  pctrl[206] = controls[10]; pctrl[207] = controls[11];

  if (!fast) {
    DspJob j1 = {0}; j1.x = state + KM_OFF_FEAT + phys * 16384; j1.z = hist_feat; j1.sites = 512;
    ctx->finish(ctx->post(kp_copy_v_worker, &j1, 2, 0, 0, 0, -1));
  }
  {
    DspJob j2 = {0}; j2.x = feat; j2.z = state + KM_OFF_FEAT + fq_head * 16384; j2.sites = 512;
    ctx->finish(ctx->post(kp_copy_v_worker, &j2, 2, 0, 0, 0, -1));
  }
  for (int i = 0; i < 64; i++) { live_mn[i] = map_feat[i]; live_mn[64 + i] = nav_feat[i]; }
  float *mq = state + KM_OFF_MN;
  for (int i = 0; i < 128; i++) { hist_mn[i] = mq[phys * 128 + i]; mq[fq_head * 128 + i] = live_mn[i]; }
  hdr[1] = (fq_head + 1) & 31;

  /* 6 & 7. On fast hit, reuse prep tr_emb/at_emb & prep KV! On miss, run exact inline tok_k fallback! */
  const float *tr_emb, *at_emb;
  if (fast) {
    tr_emb = state + KM_OFF_PREP_TR;
    at_emb = state + KM_OFF_PREP_AT;
  } else {
    kp_lin(ctx, &pf, arena, meta->mats, M_TS_TR0, M_TS_TR2, controls + 8, tmp_h, 1, 2, silu_c, 0, 0, 0);
    kp_lin(ctx, &pf, arena, meta->mats, M_TS_TR2, M_TS_AT0, tmp_h, tr_emb_b, 1, 0, 0, 0, 0, 0);
    kp_lin(ctx, &pf, arena, meta->mats, M_TS_AT0, M_TS_AT2, controls + 10, tmp_h, 1, 2, silu_c, 0, 0, 0);
    kp_lin(ctx, &pf, arena, meta->mats, M_TS_AT2, M_TS_DES0, tmp_h, at_emb_b, 1, 0, 0, 0, 0, 0);
    tr_emb = tr_emb_b;
    at_emb = at_emb_b;
    kp_run_tok_k(ctx, &pf, state, arena, meta, gelu_t, silu_c, act_bias, hist_feat, hist_mn, d_k, tr_emb, at_emb, slot, M_TS_DES0, work);
  }

  /* 8. Live tokens (tok_live, ONLY 32 tokens!) through 4-layer streaming KV Temporal Transformer! */
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_DES0, M_TS_DES2, d_live, tmp_h, 1, 2, silu_c, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_DES2, M_TS_NAV1, tmp_h, d_emb, 1, 0, 0, 0, 0, 0);
  kp_lin_ex(ctx, &pf, arena, meta->mats, M_TS_NAV1, M_TS_NAV3, live_mn, tmp_h, 1, 2, silu_c, 0, 0, 0,
            1, (const float *)(arena + meta->vecs[V_TS_NAVN_W]), (const float *)(arena + meta->vecs[V_TS_NAVN_B]), 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_TS_NAV3, M_TS_L0_QKV, tmp_h, mn_emb, 1, 0, 0, 0, 0, 0);

  const float *ptrs_l[5] = { (const float *)(arena + meta->vecs[V_TS_TPOS_L]), d_emb, tr_emb, at_emb, mn_emb };
  {
    DspJob js = {0}; js.p = ptrs_l; js.z = add_v;
    ctx->finish(ctx->post(kp_sum5_v16_worker, &js, 1, 0, 0, 0, -1));
    DspJob jt = {0}; jt.x = feat; jt.p = arena + meta->vecs[V_TS_SPOS]; jt.q = add_v; jt.z = x;
    ctx->finish(ctx->post(kp_tok32_worker, &jt, 2, 0, 0, 0, -1));
  }

  for (int i = 0; i < 4; i++) {
    int vb = V_TS_L0_BASE + i * 8, mb = M_TS_L0_QKV + i * 4;
    int next_after = (i < 3) ? (mb + 4) : M_TH_PLAN_FC;
    kp_lin_ex(ctx, &pf, arena, meta->mats, mb + 0, -1, x, qkv, 32, 0, 0, 0, 0, 0,
              1, (const float *)(arena + meta->vecs[vb + 0]), (const float *)(arena + meta->vecs[vb + 1]), 0);
    kp_ts_attn(ctx, &pf, arena, meta->mats, mb + 1, state, qkv,
               (const float *)(arena + meta->vecs[vb + 2]), (const float *)(arena + meta->vecs[vb + 3]),
               (const float *)(arena + meta->vecs[vb + 4]), (const float *)(arena + meta->vecs[vb + 5]),
               act_bias, attn_o, i, 1);
    kp_lin(ctx, &pf, arena, meta->mats, mb + 1, mb + 2, attn_o, x, 32, 0, 0, x, 0, 1);
    kp_lin_ex(ctx, &pf, arena, meta->mats, mb + 2, mb + 3, x, qkv, 32, 2, gelu_t, 0, 0, 0,
              1, (const float *)(arena + meta->vecs[vb + 6]), (const float *)(arena + meta->vecs[vb + 7]), 0);
    kp_lin(ctx, &pf, arena, meta->mats, mb + 3, next_after, qkv, x, 32, 0, 0, x, 0, 1);
  }

  /* 9. Temporal Hydra (plan, lead, lead_prob, desire_state from s_last = x[31]) */
  { DspJob j = {0}; j.x = x + 31 * 512; j.z = s_last; j.sites = 16; ctx->finish(ctx->post(kp_copy_v_worker, &j, 1, 0, 0, 0, -1)); }

  #define RUN_TH(h_idx, m_base, out_ptr, sc_vid, next_m) do { \
    DspJob jc_ = {0}; jc_.x = s_last; jc_.z = pm; jc_.sites = 16; ctx->finish(ctx->post(kp_copy_v_worker, &jc_, 1, 0, 0, 0, -1)); \
    kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, pm, tmp_h, 1, V_TH_BASE + (h_idx)*2, V_TH_BASE + (h_idx)*2 + 1, (m_base), (m_base)+1, (m_base)+2); \
    kp_lin(ctx, &pf, arena, meta->mats, (m_base)+2, (next_m), pm, (out_ptr), 1, 0, 0, 0, (sc_vid) >= 0 ? (const float *)(arena + meta->vecs[(sc_vid)]) : 0, 0); \
  } while (0)
  RUN_TH(0, M_TH_PLAN_FC,  plan_init, V_TH_SC_PLAN, M_TH_LEAD_FC);
  RUN_TH(1, M_TH_LEAD_FC,  lead,      V_TH_SC_LEAD, M_TH_LPROB_FC);
  RUN_TH(2, M_TH_LPROB_FC, lead_prob, -1,           M_TH_DES_FC);
  RUN_TH(3, M_TH_DES_FC,   desire_st, -1,           M_PDH_CTX_KV);
  #undef RUN_TH

  /* 10. Plan Diffusion Head (PDH, 33 tokens, VTCM-resident pdh_ctx across all 3 layers!) */
  kp_lin_ex(ctx, &pf, arena, meta->mats, M_PDH_CTX_KV, -1, x, qkv, 32, 0, 0, 0, 0, 0,
            2, (const float *)(arena + meta->vecs[V_PDH_CTX_N]), 0, 0);
  {
    /* DMA-load slots 0..7 of 16-bit pdh_k_w, pdh_k_wd, pdh_v_w (all 4 heads = 288 KiB) into vtcm+512K OVERLAPPED with pdh_embed! */
    KmPdhCtxVtcm16 *vc = (KmPdhCtxVtcm16 *)(ctx->vtcm + KM_VTCM_PDH_CTX);
    DspDmaDesc pdm[24] __attribute__((aligned(64)));
    int di = 0;
    for (int h = 0; h < 4; h++) {
      const uint8_t *pkw  = (const uint8_t *)(state + KM_OFF_PDH_K_W)  + h * 9 * 4096;
      const uint8_t *pkwd = (const uint8_t *)(state + KM_OFF_PDH_K_WD) + h * 9 * 1024;
      const uint8_t *pvw  = (const uint8_t *)(state + KM_OFF_PDH_V_W)  + h * 4 * 9 * 1024;
      if (di == 0) dma_start(&pdm[0], pkw, vc->k_w[h], 8 * 4096);
      else dma_chain(&pdm[di - 1], &pdm[di], pkw, vc->k_w[h], 8 * 4096);
      di++;
      dma_chain(&pdm[di - 1], &pdm[di], pkwd, vc->k_wd[h], 8 * 1024); di++;
      for (int pl = 0; pl < 4; pl++) {
        dma_chain(&pdm[di - 1], &pdm[di], pvw + pl * 9216, vc->v_w[h] + pl * 12288, 8 * 1024); di++;
      }
    }
    g_kp_pe.plan_init = plan_init; g_kp_pe.mean495 = (const float *)(arena + meta->vecs[V_PDH_MEAN495]);
    g_kp_pe.inv_std495 = (const float *)(arena + meta->vecs[V_PDH_INVSTD495]);
    g_kp_pe.mask495 = (const float *)(arena + meta->vecs[V_PDH_MASK495]);
    g_kp_pe.freqs = (const float *)(arena + meta->vecs[V_PDH_FREQS]);
    g_kp_pe.expand1 = (const float *)(arena + meta->vecs[V_PDH_EXPAND1]);
    g_kp_pe.p0_out = p0; g_kp_pe.feat_out = feat_in;
    DspJob je = {0}; int emb_gid = ctx->post(kp_pdh_embed_worker, &je, 2, 0, 0, 0, -1);
    dma_wait(&pdm[23]);
    kp_prefetch(&pf, ctx->vtcm, arena, meta->mats, M_PDH_CIN0);
    ctx->finish(emb_gid);
    DspJob jc = {0}; jc.x = state; jc.p = qkv; jc.q = arena + meta->vecs[V_PDH_CTX_KN]; jc.z = vc; jc.n = slot; jc.band = 1;
    ctx->finish(ctx->post(kp_pdh_ctx_worker, &jc, 4, 0, 0, 0, -1));
  }

  kp_lin(ctx, &pf, arena, meta->mats, M_PDH_CIN0, M_PDH_CIN3, feat_in, attn_o, 33, 0, 0, 0, 0, 0);
  kp_lin_ex(ctx, &pf, arena, meta->mats, M_PDH_CIN3, M_PDH_L0_QKV, attn_o, px_d, 33, 0, 0,
            (const float *)(arena + meta->vecs[V_PDH_CHUNK_POS]), 0, 1,
            4, (const float *)(arena + meta->vecs[V_PDH_CIN_N]), 0, silu_c);

  for (int i = 0; i < 3; i++) {
    int vb = V_PDH_L0_BASE + i * 4, mb = M_PDH_L0_QKV + i * 4;
    int next_after = (i < 2) ? (mb + 4) : M_PDH_OUT_PROJ;
    kp_lin_ex(ctx, &pf, arena, meta->mats, mb + 0, mb + 1, px_d, qkv, 33, 0, 0, 0, 0, 0,
              2, (const float *)(arena + meta->vecs[vb + 0]), 0, 0);
    kp_pdh_attn(ctx, &pf, arena, meta->mats, mb + 1, state, qkv,
                (const float *)(arena + meta->vecs[vb + 1]), (const float *)(arena + meta->vecs[vb + 2]), attn_o);
    kp_lin(ctx, &pf, arena, meta->mats, mb + 1, mb + 2, attn_o, px_d, 33, 0, 0, px_d, 0, 1);
    kp_lin_ex(ctx, &pf, arena, meta->mats, mb + 2, mb + 3, px_d, qkv, 33, 0, 0, 0, 0, 0,
              2, (const float *)(arena + meta->vecs[vb + 3]), 0, 0);
    kp_lin_ex(ctx, &pf, arena, meta->mats, mb + 3, next_after, qkv, px_d, 33, 0, 0, px_d, 0, 1,
              3, 0, 0, silu_c);
  }

  kp_lin_ex(ctx, &pf, arena, meta->mats, M_PDH_OUT_PROJ, M_PA_1, px_d, delta, 33, 0, 0, 0, 0, 0,
            2, (const float *)(arena + meta->vecs[V_PDH_OUT_N]), 0, 0);
  g_kp_pf.p0 = p0; g_kp_pf.delta = delta; g_kp_pf.mask495 = (const float *)(arena + meta->vecs[V_PDH_MASK495]);
  g_kp_pf.std495 = (const float *)(arena + meta->vecs[V_PDH_STD495]); g_kp_pf.mean495 = (const float *)(arena + meta->vecs[V_PDH_MEAN495]);
  g_kp_pf.pa_nw = (const float *)(arena + meta->vecs[V_PA_NW]); g_kp_pf.pa_nb = (const float *)(arena + meta->vecs[V_PA_NB]);
  g_kp_pf.plan_495 = plan_495; g_kp_pf.pa_ln = pa_ln;
  { DspJob j = {0}; j.p = ctx; ctx->finish(ctx->post(kp_pdh_finish_worker, &j, 1, 0, 0, 0, -1)); }

  /* 11. plan_act_proj + action (no prefetch on final layer!) */
  kp_lin(ctx, &pf, arena, meta->mats, M_PA_1, M_PA_3, pa_ln, tmp_h, 1, 2, silu_c, 0, 0, 0);
  kp_lin(ctx, &pf, arena, meta->mats, M_PA_3, M_TH_ACT_FC, tmp_h, pm, 1, 0, 0, s_last, (const float *)(arena + meta->vecs[V_PA_GATE]), 3);
  kp_mlp_gelu(ctx, &pf, arena, meta, gelu_t, pm, tmp_h, 1, V_TH_BASE + 8, V_TH_BASE + 9, M_TH_ACT_FC, M_TH_ACT_PROJ, M_TH_ACT_FIN);
  kp_lin(ctx, &pf, arena, meta->mats, M_TH_ACT_FIN, -1, pm, action, 1, 0, 0, 0, (const float *)(arena + meta->vecs[V_TH_SC_ACT]), 0);

  /* 12. Pack 2196 outputs & advance slot pointer */
  int at = 0;
  for (int k = 0; k < 887; k++) out_2196[at++] = pp_fused[k];
  for (int k = 0; k < 12; k++)  out_2196[at++] = pose[k];
  for (int k = 0; k < 18; k++)  out_2196[at++] = pp_fused[887 + k];
  for (int k = 0; k < 495; k++) out_2196[at++] = plan_495[k];
  for (int k = 0; k < 495; k++) out_2196[at++] = 0.0f;
  for (int k = 0; k < 144; k++) out_2196[at++] = lead[k];
  for (int k = 0; k < 3; k++)   out_2196[at++] = lead_prob[k];
  for (int k = 0; k < 8; k++)   out_2196[at++] = desire_st[k];
  for (int k = 0; k < 4; k++)   out_2196[at++] = action[k];
  for (int k = 0; k < 64; k++)  out_2196[at++] = map_feat[k];
  for (int k = 0; k < 64; k++)  out_2196[at++] = nav_feat[k];
  out_2196[at++] = 0.0f; out_2196[at++] = 0.0f;
  hdr[0] = (slot + 1) & 7;
}
"""


# ***** Python Custom-Kernel Wrappers (ONLY 3 kernels per frame + 1 reset + 1 prepare_next!) *****

def km_state_reset(state: Tensor) -> Tensor:
  fxn = dsp_kernel(
    "km_state_reset",
    toplevel=KM_POLICY_C,
    multi_hvx=True,
    body="DspJob j={0}; j.x=$0; dsp_ctx->finish(dsp_ctx->post(kp_state_reset_worker, &j, 1, 0, 0, 0, -1));",
  )
  return Tensor.custom_kernel(state, fxn=fxn)[0]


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


def km_policy_forward(state: Tensor, fc32: Tensor, hm: Tensor, controls: Tensor, navigation: Tensor,
                      arena: Tensor, meta: Tensor) -> Tensor:
  out = Tensor.empty(2196, dtype=dtypes.float, device=state.device)
  fxn = dsp_kernel(
    "km_policy_fwd",
    toplevel=KM_POLICY_C,
    multi_hvx=True,
    body="km_policy_run(dsp_ctx, (float *)$0, (float *)$1, (const float *)$2, (const float *)$3, "
         "(const float *)$4, (const float *)$5, (const uint8_t *)$6, (const KmPolicyMeta *)$7);",
  )
  return Tensor.custom_kernel(out, state, fc32, hm, controls, navigation, arena, meta, fxn=fxn)[0]


def km_prepare_next(state: Tensor, arena: Tensor, meta: Tensor) -> Tensor:
  fxn = dsp_kernel(
    "km_prepare_next",
    toplevel=KM_POLICY_C,
    multi_hvx=True,
    body="km_prepare_next_run(dsp_ctx, (float *)$0, (const uint8_t *)$1, (const KmPolicyMeta *)$2);",
  )
  return Tensor.custom_kernel(state, arena, meta, fxn=fxn)[0]
