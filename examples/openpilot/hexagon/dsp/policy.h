// The vision head and the three policy networks. compile_npu.py has the same order.
#pragma once
#include "float.h"
enum { FEATURE = 512, HISTORY = 129, TOKENS = 9, OUTPUTS = 2580 };
// Parameters in execution order, outside of the weight stream.
static const float *params;
static const V *take_params(int floats) { const V *p = (const V *)params; params += floats; return p; }
static const V *gelu_erf, *gelu_tanh, *silu, *logistic;          // curve tables
typedef float Row[FEATURE] __attribute__((aligned(128)));
static struct {
  Row off[HISTORY], on[HISTORY];                                 // summarized features of earlier frames
  float desire[132][8];
  int at;
} history;
static Row empty_off, empty_on, feature;
static float wide[TOKENS + 1][3 * FEATURE] __attribute__((aligned(128))), small[TOKENS + 1][3 * FEATURE] __attribute__((aligned(128)));
static float result[OUTPUTS + 32] __attribute__((aligned(128)));

static void add(float *x, const float *y, int rows, int repeat) {   // repeat: y has one row
  V *a = (V *)x; const V *b = (const V *)y;
  for (int i = 0; i < rows * 16; i++) a[i] = addf(a[i], b[repeat ? i % 16 : i]);
}
// x = x + proj(gelu(fc(norm(x))))
static void mlp(const float *x, float *y, int rows) {
  normalize((const V *)x, (V *)small, rows, 16, take_params(1024));
  matrix((float *)small, (float *)wide, rows, 512, 1024);
  rectify((V *)wide, rows * 32, gelu_tanh);
  matrix((float *)wide, (float *)small, rows, 1024, 512);
  if (y != x) for (int i = 0; i < rows * 16; i++) ((V *)y)[i] = ((const V *)x)[i];
  add(y, (float *)small, rows, 0);
}
// Two inputs: y = silu(x0 * w0 + x1 * w1 + b) * w2
static void pair_encoder(const float *x, float *y) {
  const V *p = take_params(3 * 512); V *t = (V *)wide;
  for (int i = 0; i < 16; i++) t[i] = maddf(p[i], F(x[0]), maddf(p[16 + i], F(x[1]), p[32 + i]));
  rectify(t, 16, silu);
  matrix((float *)wide, y, 1, 512, 512);
}
// One head of all tokens. Both vector threads take heads.
typedef void (*Work)(int worker, int index);
static void together(Work fn, int count);
static float queries[TOKENS][FEATURE] __attribute__((aligned(128)));
static const V *query_norm, *key_norm;
static void head_part(int worker, int h) {
  (void)worker;
  for (int i = 0; i < TOKENS; i++) {
    V *a = (V *)(wide[i] + h * 64), *b = (V *)(wide[i] + 512 + h * 64);
    normalize(a, a, 1, 2, query_norm); normalize(b, b, 1, 2, key_norm);
  }
  for (int i = 0; i < TOKENS; i++) {
    const V *a = (const V *)(wide[i] + h * 64);
    float s[TOKENS], top = -1e30f, sum = 0;
    for (int j = 0; j <= i; j++) {
      const V *b = (const V *)(wide[j] + 512 + h * 64);
      s[j] = total(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a[0], b[0]), Q6_Vqf32_vmpy_VsfVsf(a[1], b[1]))) * 0.125f;
      if (s[j] > top) top = s[j];
    }
    for (int j = 0; j <= i; j++) sum += s[j] = expf(s[j] - top);
    V v0 = Q6_V_vzero(), v1 = v0;
    for (int j = 0; j <= i; j++) {
      const V *v = (const V *)(wide[j] + 1024 + h * 64), g = F(s[j] / sum);
      v0 = Q6_Vqf32_vadd_Vqf32Vqf32(v0, Q6_Vqf32_vmpy_VsfVsf(v[0], g)); v1 = Q6_Vqf32_vadd_Vqf32Vqf32(v1, Q6_Vqf32_vmpy_VsfVsf(v[1], g));
    }
    ((V *)(queries[i] + h * 64))[0] = SF(v0); ((V *)(queries[i] + h * 64))[1] = SF(v1);
  }
}
static void attention(Row *x) {
  normalize((const V *)x, (V *)small, TOKENS, 16, take_params(1024));
  matrix((float *)small, (float *)wide, TOKENS, 512, 1536);
  // wide: per token 512 queries, 512 keys, 512 values, as 8 heads of 64
  query_norm = take_params(128); key_norm = take_params(128);
  together(head_part, 8);
  matrix((float *)queries, (float *)small, TOKENS, 512, 512);
  add((float *)x, (float *)small, TOKENS, 0);
}
// Features of 9 frames, four steps apart, to the state of the newest token.
static const float *temporal(Row *cache, int layers, const float *traffic, const float *action_t) {
  static Row x[TOKENS + 1], one;
  mlp(feature, one, 1); mlp(one, one, 1);
  for (int i = 0; i < 16; i++) ((V *)cache[history.at])[i] = ((V *)one)[i];
  const V *position = take_params(TOKENS * 512);
  for (int t = 0; t < TOKENS; t++) {
    const V *c = (const V *)cache[(history.at + HISTORY - 4 * (TOKENS - 1 - t)) % HISTORY];
    for (int i = 0; i < 16; i++) ((V *)x[t])[i] = addf(c[i], position[t * 16 + i]);
  }
  // Desire: the maximum over groups of four frames, 25 groups per token.
  static float groups[33][8] __attribute__((aligned(128))), d[TOKENS + 1][256] __attribute__((aligned(128)));
  for (int g = 0; g < 33; g++) for (int k = 0; k < 8; k++) {
    float m = history.desire[g * 4][k];
    for (int i = 1; i < 4; i++) if (history.desire[g * 4 + i][k] > m) m = history.desire[g * 4 + i][k];
    groups[g][k] = m;
  }
  // Token t sees groups t..t+24: 200 values from groups[t]. The other 56 inputs stay zero.
  for (int t = 0; t < TOKENS; t++) {
    const HVX_UVector *g = (const HVX_UVector *)groups[t];
    for (int i = 0; i < 6; i++) ((V *)d[t])[i] = g[i];
    for (int i = 192; i < 200; i++) d[t][i] = groups[t][i];
  }
  matrix((float *)d, (float *)wide, TOKENS, 256, 512);
  rectify((V *)wide, TOKENS * 16, silu);
  matrix((float *)wide, (float *)small, TOKENS, 512, 512);
  add((float *)x, (float *)small, TOKENS, 0);
  pair_encoder(traffic, (float *)small); add((float *)x, (float *)small, TOKENS, 1);
  pair_encoder(action_t, (float *)small); add((float *)x, (float *)small, TOKENS, 1);
  for (int l = 0; l < layers; l++) { attention(x); mlp((float *)x, (float *)x, TOKENS); }
  return x[TOKENS - 1];
}
static void put(int at, const float *x, int n, const float *scale) { for (int i = 0; i < n; i++) result[at + i] = scale ? x[i] * scale[i] : x[i]; }

// The vision head: both vector threads take groups of 32 channels.
static struct { const V *codes, *steps; float *mean, *gate; } head;
static void head_mean_part(int worker, int c) {
  const V *codes = head.codes, low = Q6_V_vsplat_R(0xffff);
  V s = Q6_V_vzero();
  for (int i = 0; i < 16; i++) { V v = codes[c * 16 + i]; s = Q6_Vw_vadd_VwVw(s, Q6_Vw_vadd_VwVw(Q6_V_vand_VV(v, low), Q6_Vuw_vlsr_VuwR(v, 16))); }
  ((V *)head.mean)[c] = mulf(mulf(to_float(Q6_Vw_vsub_VwVw(s, Q6_V_vsplat_R(32 * 32768))), head.steps[c]), F(1.0f / 32));
  (void)worker;
}
static void head_gelu_part(int worker, int c) {
  const V *codes = head.codes, center = Q6_V_vsplat_R(32768), low = Q6_V_vsplat_R(0xffff);
  const V g = mulf(((V *)head.gate)[c], head.steps[c]); V s = Q6_V_vzero();
  for (int i = 0; i < 16; i++) {
    V v = codes[c * 16 + i], x[2];
    x[0] = mulf(to_float(Q6_Vw_vsub_VwVw(Q6_V_vand_VV(v, low), center)), g); x[1] = mulf(to_float(Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(v, 16), center)), g);
    rectify(x, 2, gelu_erf);
    s = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vadd_Vqf32Vsf(s, x[0]), x[1]);
  }
  ((V *)head.mean)[c] = mulf(SF(s), F(1.0f / 32));
  (void)worker;
}
// codes: the last vision tensor, 1024 channels on 32 sites. steps: value per code.
static void vision_head(const V *codes) {
  static float mean[1024] __attribute__((aligned(128))), gate[1024] __attribute__((aligned(128))), hidden[64] __attribute__((aligned(128)));
  head.codes = codes; head.steps = take_params(1024); head.mean = mean; head.gate = gate;
  together(head_mean_part, 32);
  matrix(mean, hidden, 1, 1024, 64);
  for (int i = 0; i < 2; i++) ((V *)hidden)[i] = POSITIVE(((V *)hidden)[i]);
  matrix(hidden, gate, 1, 64, 1024);
  sigmoid((V *)gate, 32, logistic);
  together(head_gelu_part, 32);
  matrix(mean, feature, 1, 1024, 512);
}
static void policy(const float *desire, const float *traffic, const float *action_t) {
  static Row x, h;
  static float out[1024] __attribute__((aligned(128)));
  for (int i = 0; i < 131; i++) for (int k = 0; k < 8; k++) history.desire[i][k] = history.desire[i + 1][k];
  for (int k = 0; k < 8; k++) history.desire[131][k] = desire[k];
  history.at = (history.at + 1) % HISTORY;
  // Point policy: lanes, edges, meta, desire prediction, device angles, road transform, then pose.
  mlp(feature, x, 1); mlp(x, x, 1);
  matrix(x, out, 1, 512, 928);
  put(0, out, 887, 0); put(899, out + 887, 18, 0);
  mlp(x, h, 1); matrix(h, out, 1, 512, 32); put(887, out, 12, (const float *)take_params(32));
  // Off policy
  const float *s = temporal(history.off, 4, traffic, action_t);
  mlp(s, h, 1); matrix(h, out, 1, 512, 992); put(917, out, 990, (const float *)take_params(992));
  mlp(s, h, 1); matrix(h, out, 1, 512, 160); put(1907, out, 144, (const float *)take_params(160));
  mlp(s, h, 1); matrix(h, out, 1, 512, 32); put(2051, out, 3, 0);
  mlp(s, h, 1); matrix(h, out, 1, 512, 32); put(2062, out, 4, (const float *)take_params(32));
  mlp(s, h, 1); matrix(h, out, 1, 512, 32); put(2054, out, 8, 0);
  // On policy: a correction of the first two actions
  static Row y;
  s = temporal(history.on, 1, traffic, action_t);
  pair_encoder(result + 2062, (float *)small);
  for (int i = 0; i < 16; i++) ((V *)y)[i] = addf(((const V *)s)[i], ((V *)small)[i]);
  mlp(y, h, 1); matrix(h, out, 1, 512, 32);
  result[2062] += out[0]; result[2063] += out[1];
  put(2066, feature, 512, 0); result[2578] = result[2579] = 0;
}
static void reset_history(void) {
  for (int t = 0; t < HISTORY; t++) for (int i = 0; i < 16; i++) { ((V *)history.off[t])[i] = ((V *)empty_off)[i]; ((V *)history.on[t])[i] = ((V *)empty_on)[i]; }
  for (int i = 0; i < 132; i++) for (int k = 0; k < 8; k++) history.desire[i][k] = 0;
  history.at = 0;
}
