// Single-precision vectors. The vector unit computes in its own format (qf32), and SF() converts back.
#pragma once
#include "team.h"
extern float sqrtf(float), expf(float);
static inline int bits(float x) {
  union {
    float f;
    int i;
  } u = {.f = x};
  return u.i;
}
static inline float real(int x) {
  union {
    int i;
    float f;
  } u = {.i = x};
  return u.f;
}
#define F(x) Q6_V_vsplat_R(bits(x))
#define SF Q6_Vsf_equals_Vqf32
static inline V mulf(V a, V b) { return SF(Q6_Vqf32_vmpy_VsfVsf(a, b)); }
static inline V addf(V a, V b) { return SF(Q6_Vqf32_vadd_VsfVsf(a, b)); }
static inline V subf(V a, V b) { return SF(Q6_Vqf32_vsub_VsfVsf(a, b)); }
static inline V maddf(V a, V b, V c) { return SF(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(a, b), c)); }  // a * b + c
// 1.5 * 2^23 puts an integer below 2^22 in the low mantissa bits.
#define MAGIC 12582912.0f
static inline V to_float(V i) { return subf(Q6_Vw_vadd_VwVw(i, F(MAGIC)), F(MAGIC)); }
// Integers of any size. to_float() can be wrong by one: the format of the vector unit has an implied half bit. This one puts the bits together.
static inline V whole_to_float(V i) {
  const V a = Q6_Vw_vmax_VwVw(Q6_Vw_vabs_Vw(i), Q6_V_vsplat_R(1)), n = Q6_Vuw_vcl0_Vuw(a), m = Q6_Vw_vasl_VwVw(a, n);
  return Q6_V_vor_VV(Q6_V_vand_VV(i, Q6_V_vsplat_R(0x80000000)), Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(158), n), 23),
                                                                                 Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(m, 8), Q6_V_vsplat_R(0x7fffff))));
}
static inline V roots(V x) {  // 1 / sqrt(x), error below 1e-5. sim.py has the same steps in ordinary single precision: the last bit can differ
  V y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5f375a86), Q6_Vuw_vlsr_VuwR(x, 1));
  const V h = mulf(x, F(0.5f));
  for (int i = 0; i < 2; i++) y = mulf(y, subf(F(1.5f), mulf(h, mulf(y, y))));
  return y;
}
static inline V nearest_codes(V x, float scale, int limit) {
  const V i = Q6_Vw_vsub_VwVw(maddf(x, F(scale), F(MAGIC)), F(MAGIC));
  return Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i, Q6_V_vsplat_R(limit)), Q6_V_vsplat_R(-limit));
}
// 16 vectors with 16 pairs of words each: the sums of the pairs, in order. Destroys a.
static inline V pair_sums(V *a) {
  for (int n = 8; n; n >>= 1)
    for (int i = 0; i < n; i++) {
      const VV w = Q6_W_vshuff_VVR(a[i + n], a[i], -8);
      a[i] = Q6_Vw_vadd_VwVw(Q6_V_lo_W(w), Q6_V_hi_W(w));
    }
  return a[0];
}
