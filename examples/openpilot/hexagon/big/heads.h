// The inputs and the output networks of the policy in single precision. There is only one token per frame, so memory limits the speed: 8-bit weights, and 16
// bits in the last layers. export.py writes the parameters and the weights in the order of the calls below.
#pragma once
#include "attention.h"
#include "float.h"
enum { FEATURE = 512, OUTPUTS = 2066 };
static const float *params;
static const V *take_params(int floats) {
  const V *p = (const V *)params;
  params += floats;
  return p;
}
static const V *gelu_curve, *silu_curve;
typedef float Row[FEATURE] __attribute__((aligned(128)));
static float wide[3 * FEATURE] __attribute__((aligned(128))), small[3 * FEATURE] __attribute__((aligned(128))),
    result[OUTPUTS + 64] __attribute__((aligned(128)));
// y = x + proj(gelu(fc(norm(x))))
static void mlp(const float *x, float *y) {
  normalize((const V *)x, (V *)small, 1, 16, take_params(1024));
  matrix8(small, wide, 1, 512, 1024);
  rectify((V *)wide, 32, gelu_curve);
  const V *scale = take_params(1024);  // of the inputs of the next matrix
  for (int i = 0; i < 32; i++) ((V *)wide)[i] = mulf(((V *)wide)[i], scale[i]);
  matrix8(wide, small, 1, 1024, 512);
  for (int i = 0; i < 16; i++) ((V *)y)[i] = addf(((const V *)x)[i], ((V *)small)[i]);
}
static void put(int at, const float *x, int n, const float *scale) {
  for (int i = 0; i < n; i++) result[at + i] = scale ? x[i] * scale[i] : x[i];
}
static void heads(const float *mean, const float *off, const float *on) {
  static Row x, h;
  static float out[1024] __attribute__((aligned(128)));
  // Lanes, edges, meta, desire prediction, camera angles, road transform, then pose
  mlp(mean, x);
  mlp(x, x);
  matrix(x, out, 1, 512, 928);
  put(0, out, 887, 0);
  put(899, out + 887, 18, 0);
  mlp(x, h);
  matrix(h, out, 1, 512, 32);
  put(887, out, 12, (const float *)take_params(32));
  mlp(off, h);
  matrix(h, out, 1, 512, 992);
  put(917, out, 990, (const float *)take_params(992));
  mlp(off, h);
  matrix(h, out, 1, 512, 160);
  put(1907, out, 144, (const float *)take_params(160));
  mlp(off, h);
  matrix(h, out, 1, 512, 32);
  put(2051, out, 3, 0);
  mlp(off, h);
  matrix(h, out, 1, 512, 32);
  put(2054, out, 8, 0);
  mlp(on, h);
  matrix(h, out, 1, 512, 32);
  put(2062, out, 4, (const float *)take_params(32));
}

// ***** desire, traffic side and delays *****
// Two layers: silu(x * A + a) * B. A and B are stored by input: 16 vectors for each.
typedef struct {
  const V *A, *a, *B;
  int inputs;
} Encoder;
static Encoder encoder[2][3];  // per side: desire (25 groups x 8), traffic side, delays
static const V *inverse_step[2];  // codes of the residual per unit
static void encode(const Encoder *e, const float *x, V y[16]) {
  V t[16];
  for (int i = 0; i < 16; i++) t[i] = e->a[i];
  for (int k = 0; k < e->inputs; k++)
    if (x[k] != 0.0f) {
      const V v = F(x[k]);
      for (int i = 0; i < 16; i++) t[i] = maddf(e->A[k * 16 + i], v, t[i]);
    }
  rectify(t, 16, silu_curve);
  V s[16];
  for (int i = 0; i < 16; i++) s[i] = Q6_V_vzero();
  const float *f = (const float *)t;
  for (int k = 0; k < FEATURE; k++) {
    const V v = F(f[k]);
    if (!(k & 7) && k + 16 < FEATURE) fetch(e->B + (k + 8) * 16, 16384);
    for (int i = 0; i < 16; i++) s[i] = Q6_Vqf32_vadd_Vqf32Vqf32(s[i], Q6_Vqf32_vmpy_VsfVsf(e->B[k * 16 + i], v));
  }
  for (int i = 0; i < 16; i++) y[i] = SF(s[i]);
}
// The same desires come back for many frames: keep the last results.
enum { KEPT = 48, WINDOW = 25 * 8 };
static struct {
  float x[WINDOW];
  V y[2][16];
  int valid;
} kept[KEPT];
static int next_kept, encoded;
static float seen[4], desires[132][8], windows[FRAMES][WINDOW];
static V others[2][16];
static float guess[FRAMES][WINDOW];
static int guessed_once;
// Encodings of the nine tokens for a history of desires. windows: the inputs of the codes in out
static void encode_tokens(float (*past)[8], float (*last)[WINDOW], V (*out)[FRAMES][CT], int changed) {
  for (int t = 0; t < FRAMES; t++) {  // the largest value in groups of four frames, 25 groups per token
    float v[WINDOW];
    int same = !changed;
    for (int g = 0; g < 25; g++)
      for (int c = 0; c < 8; c++) {
        float m = past[(t + g) * 4][c];
        for (int k = 1; k < 4; k++)
          if (past[(t + g) * 4 + k][c] > m) m = past[(t + g) * 4 + k][c];
        v[g * 8 + c] = m;
        if (m != last[t][g * 8 + c]) same = 0;
      }
    if (same) continue;
    int at = -1;
    for (int k = 0; k < KEPT && at < 0; k++)
      if (kept[k].valid) {
        int equal = 1;
        for (int c = 0; c < WINDOW && equal; c++) equal = kept[k].x[c] == v[c];
        if (equal) at = k;
      }
    if (at < 0) {
      at = next_kept;
      next_kept = (next_kept + 1) % KEPT;
      for (int c = 0; c < WINDOW; c++) kept[at].x[c] = v[c];
      for (int s = 0; s < 2; s++) encode(&encoder[s][0], v, kept[at].y[s]);
      kept[at].valid = 1;
    }
    for (int s = 0; s < 2; s++)
      for (int c = 0; c < CT; c++) {
        float y[32] __attribute__((aligned(128)));
        int16_t q[64] __attribute__((aligned(128)));
        *(V *)y = mulf(addf(kept[at].y[s][c], others[s][c]), inverse_step[s][c]);
        for (int k = 0; k < 32; k++) q[2 * k] = q[2 * k + 1] = nearest(y[k], 32767);
        out[s][t][c] = *(V *)q;
      }
    for (int c = 0; c < WINDOW; c++) last[t][c] = v[c];
  }
}
static void encode_task(const Job *j, int w, int i) {  // the new desire, traffic side and delays of this frame
  const float *x = j->p;
  int changed = !encoded;
  (void)w;
  (void)i;
  for (int k = 0; k < 131; k++)
    for (int c = 0; c < 8; c++) desires[k][c] = desires[k + 1][c];
  for (int c = 0; c < 8; c++) desires[131][c] = x[c];
  if (!encoded || x[8] != seen[0] || x[9] != seen[1] || x[10] != seen[2] || x[11] != seen[3]) {
    for (int k = 0; k < 4; k++) seen[k] = x[8 + k];
    for (int s = 0; s < 2; s++) {
      V a[16], b[16];
      encode(&encoder[s][1], seen, a);
      encode(&encoder[s][2], seen + 2, b);
      for (int k = 0; k < 16; k++) others[s][k] = addf(a[k], b[k]);
    }
    changed = 1;
    guessed_once = 0;
  }
  encode_tokens(desires, windows, encodings, changed);
  encoded = 1;
  // The known keys and values are only valid for the same encodings of the old frames.
  if (known_for >= 0) {
    V d = Q6_V_vzero();
    for (int s = 0; s < 2; s++)
      for (int t = 0; t < OLD; t++)
        for (int c = 0; c < CT; c++) d = Q6_V_vor_VV(d, XOR(encodings[s][t][c], guessed[s][t][c]));
    for (int k = 64; k >= 4; k >>= 1) d = Q6_V_vor_VV(d, Q6_V_vror_VR(d, k));
    if (Q6_R_vextract_VR(d, 0)) known_for = -1;
  }
}
static void guess_task(const Job *j, int w, int i) {  // the next frame probably has no new desire, and the same delays
  static float later[132][8];
  (void)j;
  (void)w;
  (void)i;
  for (int k = 0; k < 131; k++)
    for (int c = 0; c < 8; c++) later[k][c] = desires[k + 1][c];
  for (int c = 0; c < 8; c++) later[131][c] = 0;
  encode_tokens(later, guess, guessed, !guessed_once);
  guessed_once = 1;
}
static void forget(void) {
  encoded = guessed_once = 0;
  known_for = -1;
  for (int k = 0; k < 132; k++)
    for (int c = 0; c < 8; c++) desires[k][c] = 0;
  for (int k = 0; k < KEPT; k++) kept[k].valid = 0;
  next_kept = 0;
}
