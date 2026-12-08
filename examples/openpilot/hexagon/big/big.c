// The big driving model on the Hexagon DSP: one call per frame
#include "heads.h"
static struct {
  uint8_t *model;
  unsigned size, loaded;
  const uint8_t *vision, *off, *on, *floats;
  V *memory;
  const V *empty[2], *steps[3];
  const float *start;
  uint8_t *frames[5];
  const uint32_t *lists[2];
  int counts[2], ready, at;
} S;
enum { CAMERA = 2 * 6 * 128 * 256 };
// Header words: magic, bytes of the parameters, number of chunks in the list, bytes of the chunk data, then offsets in the parameters. Then the parameters, the
// list (offset, size), and the chunks.
static int prepare(void) {
  const uint32_t *h = (const uint32_t *)S.model;
  if (h[0] != 0x31474942) return 6;
  const uint8_t *p = S.model + 128;
  list = (const uint32_t *)(p + h[1]);
  S.vision = p;
  S.off = p + h[4];
  S.on = p + h[5];
  S.floats = p + h[6];
  uint8_t *data = S.model + 128 + h[1] + ((h[2] * 8 + 127) & ~127u);
  for (uint8_t *q = data; q < S.model + S.size; q += 32) __asm__ volatile("dccleaninva(%0)" : : "r"(q) : "memory");  // DMA reads DDR behind the caches
  stream.base = data;
  S.lists[0] = list;
  S.counts[0] = h[2] - h[7];
  S.lists[1] = list + 2 * (h[2] - h[7]);
  S.counts[1] = h[7];  // the second list is for prepare_next()
  // Constants: tables, start values and steps, encoders
  const V *c = (const V *)S.floats;
  exp_lines = c;
  c += 4;
  gelu_curve = c;
  c += 4;
  silu_curve = c;
  c += 4;
  for (int s = 0; s < 2; s++) {
    S.empty[s] = c;
    c += CT;
  }
  for (int s = 0; s < 3; s++) {
    S.steps[s] = c;
    c += 16;
  }  // value per code: features, off, on
  for (int s = 0; s < 2; s++) {
    inverse_step[s] = c;
    c += 16;
    for (int k = 0; k < 3; k++) {
      Encoder *e = &encoder[s][k];
      e->inputs = k ? 2 : 200;
      e->A = c;
      c += e->inputs * 16;
      e->a = c;
      c += 16;
      e->B = c;
      c += FEATURE * 16;
    }
  }
  S.start = (const float *)c;
  if (!(S.memory = memalign(4096, 2 * HISTORY * 32768 + 65536 + 8 * KEEP * 128 + 65536))) return 4;
  for (int i = 0; i < 5; i++)
    if (!(S.frames[i] = memalign(4096, CAMERA))) return 4;
  history[0] = S.memory;
  history[1] = S.memory + HISTORY * 256;
  known = history[1] + HISTORY * 256 + 512;
  for (int i = 0; i < 16; i++)
    for (int j = 0; j < 32; j++)
      for (int s = 0; s < 2; s++) ((uint16_t *)&diagonal[i])[2 * j + s] = j <= 2 * i + s ? 0xffff : 0;
  S.ready = 1;
  return 0;
}
static void reset(void) {  // frames before the start: the summary of an empty feature
  for (int s = 0; s < 2; s++)
    for (int f = 0; f < HISTORY; f++)
      for (int c = 0; c < CT; c++)
        for (int i = 0; i < 16; i++) history[s][(f * CT + c) * 16 + i] = S.empty[s][c];
  for (int i = 0; i < 5; i++)
    for (int k = 0; k < CAMERA / 128; k++) ((V *)S.frames[i])[k] = Q6_V_vzero();
  now = 0;
  S.at = 0;
  forget();
}
static void tap_task(const Job *j, int w, int i) {
  copy(j->z, j->x, j->n);
  (void)w;
  (void)i;
}
static void constants_task(const Job *j, int w, int i) {  // the tables of the policy, in VTCM
  const V sign = SIGN;
  V *f = j->z;
  const V *a = j->x;
  (void)w;
  (void)i;
  for (int k = 0; k < 4; k++) exp_table[k] = exp_lines[k];
  ((V *)A.plain)[0] = Q6_V_vsplat_R(16 << 10);
  ((V *)A.plain)[1] = Q6_V_vsplat_R(32768);
  if (f)
    for (int k = 0; k < 256; k++) f[k] = XOR(a[k], sign);
}
static void camera_task(const Job *j, int w, int i) {
  fetch(j->x + i * 256, 32768);
  copy(j->z + i * 256, j->x + i * 256, 256);
  (void)w;
}
static V features[256];
static Row mean, state[2];
static void values(const V *codes, const V *steps, float *out, int last) {  // signed codes of a frame to values: the mean of the tokens, or the last token
  for (int c = 0; c < CT; c++) {
    V s;
    if (last) s = Q6_Vw_vasr_VwR(codes[c * 16 + 15], 16);
    else {
      VV t = Q6_W_vcombine_VV(Q6_V_vzero(), Q6_V_vzero());
      for (int i = 0; i < 16; i++) t = Q6_Ww_vaddacc_WwVhVh(t, codes[c * 16 + i], Q6_V_vzero());
      s = Q6_Vw_vadd_VwVw(Q6_V_lo_W(t), Q6_V_hi_W(t));
    }
    ((V *)out)[c] = mulf(mulf(to_float(s), steps[c]), F(last ? 1.0f : 1.0f / 32));
  }
}
static void values_task(const Job *j, int w, int i) {
  values(j->x, j->p, (float *)j->z, j->n);
  (void)w;
  (void)i;
}
static __attribute__((noinline)) void last_part(void *out) {  // this thread uses both the matrix engine and the vector unit
  params = S.start;
  engine = M.base;
  heads(mean, state[0], state[1]);
  memcpy(out, result, OUTPUTS * 4);
}
static void begin(int which) {  // threads, tables and the weight stream of a call
  memset(busy, 0, sizeof(busy));
  memset(low_busy, 0, sizeof(low_busy));
  clock0 = started = HAP_perf_get_time_us();
  dead = 0;
  M.base = (V *)E_.vtcm;
  stream.vtcm = E_.vtcm + (2048 - SLOTS * 66) * 1024;
  gelu_lines = (V *)stream.vtcm - 2;
  list = S.lists[which];
  stream.count = S.counts[which];
  cursor = S.vision;
  team_start();
  Job g = {.z = gelu_lines - 2, .p = take(512), .n = 4};
  finish(post(params_task, &g, 1, 0, 0, 0, -1));  // two kinds of gelu
}
// In the pause after a frame: keys and values of the old frames in the next window. Without it, the next frame computes them itself.
static int prepare_next(void) {
  tap_at = 0;
  timing = 0;
  known_for = -1;
  begin(1);
  Job e = {0};
  const int guess = post(guess_task, &e, 1, 0, 0, 0, -1);
  stream_start();
  policy_plan();
  Job c = {.z = 0};
  finish(post(constants_task, &c, 1, 0, 0, 0, guess));
  for (int s = 0; s < 2; s++) {
    cursor = s ? S.on : S.off;
    prepare_side(s);
  }
  stream_stop();
  team_stop();
  if (dead || stream.used != stream.count) return 5;
  known_for = (now + 1) % HISTORY;
  return 0;
}
static int run(Arg *a) {  // {tap_at, tap_what}, desire[8], traffic[2], delays[2]; images -> outputs or a tensor, times
  const int *p = a[0].b.p;
  const uint8_t *planes[24];
  tap_at = p[0];
  tap_what = p[1];
  // The model sees each camera now and four frames ago: 2 x {old, new} x 6 planes.
  uint8_t *const newest = S.frames[S.at];
  const uint8_t *old = S.frames[(S.at + 1) % 5];
  for (int i = 0; i < 24; i++) planes[i] = (i / 6 & 1 ? newest : old) + (i / 12 * 6 + i % 6) * 32768;
  images = planes;
  timing = a[3].b.p;
  timed = 0;
  begin(0);
  Job e = {.p = p + 2};
  const int encoding = post(encode_task, &e, 1, 0, 0, 0, -1);
  stream_start();
  Job c = {.x = a[1].b.p, .z = (V *)newest};
  finish(post(camera_task, &c, 12, 1, 0, 0, -1));
  S.at = (S.at + 1) % 5;
  mark();
  V *r = vision();
  int done = 0;
  if (r && tap_at != 150) {
    finish(encoding);
    now = (now + 1) % HISTORY;
    const int fast = known_for == now;
    if (fast) newest_plan();
    else policy_plan();
    Job c = {.z = features, .x = r};
    finish(post(constants_task, &c, 1, 0, 0, 0, encoding));
    if (fast) {
      load_set(0);
      load_set(1);
    }
    Job v = {.z = (V *)mean, .x = features, .p = S.steps[0], .n = 0};
    post(values_task, &v, 1, 0, 0, 0, -1);
    for (int s = 0; s < 2; s++) {
      cursor = s ? S.on : S.off;
      temporal(s, features);
      if (tap_at >= 200 + s * 10 && tap_at < 210 + s * 10) {
        r = A.x;
        break;
      }
      Job t = {.z = (V *)state[s], .x = A.x + (FRAMES - 1) * 256, .p = S.steps[1 + s], .n = 1};
      finish(post(values_task, &t, 1, 0, 0, 0, -1));
      mark();
      done = s;
    }
  }
  if (!done) {  // a test wants a tensor
    Job t = {.z = a[2].b.p, .x = r ? r : tap_at < 100 && tap_what == 1 ? M.z : tap_at < 100 && tap_what == 2 ? M.h : M.x, .n = a[2].b.n / 128};
    finish(post(tap_task, &t, 1, 0, 0, 0, -1));
    stream_stop();
  }
  team_stop();
  if (done && !dead) {
    qurt_hvx_lock(1);
    last_part(a[2].b.p);
    qurt_hvx_unlock();
    mark();
  }
  return dead ? 7 : done && stream.used != stream.count ? 5 : 0;
}
// ../dsp/model.c has the driver monitoring model. It uses the same engine, one call after the other.
extern int small_invoke(unsigned sc, Arg *a);
int shared_engine(unsigned *grant, void **vtcm) {
  const int rc = E_.grant ? 0 : open_engine(2 << 20);
  *grant = E_.grant;
  *vtcm = E_.vtcm;
  return rc;
}
static int invoke(unsigned sc, Arg *a) {
  const unsigned method = (sc >> 24) & 31, ins = (sc >> 16) & 255, outs = (sc >> 8) & 255;
  if (method == 0) {
    if (outs && a && a[ins].b.n >= 8) *(Handle *)a[ins].b.p = 1;
    return 0;
  }
  if (method == 1) {
    small_invoke(1u << 24, 0);
    free(S.model);
    free(S.memory);
    for (int i = 0; i < 5; i++) free(S.frames[i]);
    memset(&S, 0, sizeof(S));
    return 0;
  }
  if (method == 2) {  // a part of the model: {size, offset}, bytes
    const unsigned *p = a[0].b.p;
    if (!S.model) {
      if (!(S.model = memalign(4096, p[0]))) return 4;
      S.size = p[0];
    }
    memcpy(S.model + p[1], a[1].b.p, a[1].b.n);
    S.loaded += a[1].b.n;
    return S.loaded < S.size ? 0 : prepare();
  }
  if (method >= 6 && method <= 8) return small_invoke(sc, a);  // driver monitoring: load, start, run
  if (method == 4 && S.ready) {
    int rc = E_.grant ? 0 : open_engine(2 << 20);
    if (!rc) reset();
    return rc;
  }
  if (method == 5) {
    small_invoke(5u << 24, 0);
    close_engine();
    return 0;
  }
  if (method == 9 && E_.grant) {
    HAP_compute_res_hmx_lock(E_.grant);
    const int rc = prepare_next();
    HAP_compute_res_hmx_unlock(E_.grant);
    return rc;
  }
  if (method == 3 && E_.grant) {
    HAP_compute_res_hmx_lock(E_.grant);
    const int rc = run(a);
    HAP_compute_res_hmx_unlock(E_.grant);
    return rc;
  }
  return 0x8000040e;
}
// Only the two worker threads use the vector unit while the networks run. The compiler can use vector instructions in every function.
int big_invoke(Handle h, unsigned sc, Arg *a) {
  (void)h;
  const unsigned method = (sc >> 24) & 31;
  if (method == 3 || method == 9) return invoke(sc, a);
  qurt_hvx_lock(1);
  int rc = invoke(sc, a);
  qurt_hvx_unlock();
  return rc;
}
