// The vision network of the big model: ConvNeXt with 3, 3, 27 and 3 blocks. export.py writes the parameters in the order of the calls below.
#pragma once
#include "matrix.h"
#include "vector.h"
enum { KB = 8, RING_B = 4 };  // vectors per KB. RING_B: output tiles of the second matrix that wait for their residual
typedef struct {
  int spare[32];
  GeluTile gelu[];
} BlockParams;  // then NormParams and the filters
static const uint8_t *cursor;  // parameters in execution order
static const void *take(int bytes) {
  const void *p = cursor;
  cursor += (bytes + 127) & ~127;
  return p;
}
static struct {
  V *base, *x, *z, *h, *b, *fi;
} M;  // VTCM
static int busy[RING_B] __attribute__((aligned(64)));
enum { LOWS = 8 };
static int low_busy[LOWS] __attribute__((aligned(64)));  // the first stage has 16-bit weights: output tiles of the second pass
static int tap_at, tap_what;  // for tests: stop after this step
static unsigned *timing;
static int timed;
static Handle clock0;
// Microseconds after each step
static void mark(void) {
  if (timing && timed < 96) timing[timed++] = HAP_perf_get_time_us() - clock0;
}

// ***** tasks *****
static void gelu_task(const Job *j, int w, int i) {  // `per` hidden tiles
  const BlockParams *p = j->p;
  (void)w;
  for (int n = i * j->per; n < (i + 1) * j->per && n < j->hidden; n++) gelu_tile(j->h + n * 16, j->hidden * 16, j->sites, &p->gelu[n], gelu_lines);
}
static void gelu2_task(const Job *j, int w, int i) {  // q: the second pass
  const BlockParams *p = j->p;
  (void)w;
  for (int n = i * j->per; n < (i + 1) * j->per; n++) {
    gelu_tile2(j->h + n * 16, j->hidden * 16, j->sites, &p->gelu[n], gelu_lines, (const V *)j->q + n % LOWS * j->sites * 16);
    STORE(low_busy[n % LOWS], 0);
  }
}
static void update2_task(const Job *j, int w, int c) {
  const V sign = SIGN;
  const V *b = j->b + c % RING_B * j->sites * 16, *l = (const V *)j->q + c % LOWS * j->sites * 16;
  V *x = j->x + c * 16;
  (void)w;
  for (int t = 0; t < j->sites; t++, b += 16, l += 16, x += j->tiles * 16)
    for (int i = 0; i < 16; i++) x[i] = Q6_Vh_vadd_VhVh_sat(x[i], XOR(Q6_Vuh_vadd_VuhVuh_sat(b[i], l[i]), sign));
  STORE(busy[c % RING_B], 0);
  STORE(low_busy[c % LOWS], 0);
}
static void add_residual(const Job *j, int c) {
  const V sign = SIGN;
  const V *b = j->b + c % RING_B * j->sites * 16;
  V *x = j->x + c * 16;
  for (int t = 0; t < j->sites; t++, b += 16, x += j->tiles * 16)
    for (int i = 0; i < 16; i++) x[i] = Q6_Vh_vadd_VhVh_sat(x[i], XOR(b[i], sign));
  STORE(busy[c % RING_B], 0);
}
static void update_task(const Job *j, int w, int c) {
  add_residual(j, c);
  (void)w;
}
// Depthwise filter of channel tile c. q: filters. n: channel tiles in z, with the low parts
static void filter_task(const Job *j, int w, int c) {
  const V *f = (const V *)j->q + c * FILTER;
  if (c + 2 < j->tiles) fetch(f + 2 * FILTER, FILTER * 128);
  const int rows = j->per ? j->per : j->height, first = j->band * rows;
  depthwise_rows(scratch[w], M.x + c * 16, j->tiles * 16, j->z + c * 16, j->n * 16, f, j->height, j->width, first, first + rows);
}
static void update_filter_task(const Job *j, int w, int c) {
  add_residual(j, c);
  filter_task(j, w, c);
}
static void norm_task(const Job *j, int w, int t) {  // one site tile, for the matrix engine
  const NormParams *p = j->p;
  V *z = j->z + t * j->n * 16;
  (void)w;
  norm_tile(z, z, j->tiles, p, j->q ? (const V *)j->q : p->fi, 0x8000, j->tiles * 16, j->n - j->tiles);
}
static void params_task(const Job *j, int w, int i) {
  copy(j->z, j->p, j->n);
  (void)w;
  (void)i;
}

// ***** stem *****
// 4 x 4 pixels of 24 planes: 384 channels. Codes: pixel * 256, and pixel + 32640 (the low parts).
static const uint8_t *const *images;
static void pixels_task(const Job *j, int w, int t) {
  const int site = j->band * 4 + t, row = site / 2, half = site % 2;
  V *out = j->z + t * 24 * 16;
  const V none = Q6_V_vzero(), offset = splat(32640);
  (void)w;
  for (int k = 0; k < 12; k++) {
    V v[8], a[8];
    for (int i = 0; i < 8; i++) v[i] = ((const V *)(images[2 * k + i / 4] + (row * 4 + i % 4) * 256))[half];
    for (int i = 0; i < 4; i++) {
      VV p = Q6_W_vshuff_VVR(v[i + 4], v[i], -4);
      a[i] = Q6_V_lo_W(p);
      a[i + 4] = Q6_V_hi_W(p);
    }  // sites 0-15, 16-31: v_i, v_i+4
    for (int i = 0; i < 8; i += 4)
      for (int m = 0; m < 2; m++) {
        VV p = Q6_W_vshuff_VVR(a[i + m + 2], a[i + m], -8);
        v[i + m] = Q6_V_lo_W(p);
        v[i + m + 2] = Q6_V_hi_W(p);
      }  // v0 v4 v2 v6, v1 v5 v3 v7
    for (int i = 0; i < 8; i += 2) {  // 8 sites per i
      VV p = Q6_W_vshuff_VVR(v[i + 1], v[i], -16);
      for (int m = 0; m < 2; m++) {
        const V four = m ? Q6_V_hi_W(p) : Q6_V_lo_W(p);  // 4 sites x 32 bytes
        for (int q = 0; q < 2; q++) {
          const V s = Q6_V_vror_VR(four, 64 * q), both = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(s, 32), s, -1));
          const V high = Q6_V_lo_W(Q6_W_vshuff_VVR(both, none, -1)), at = Q6_V_lo_W(Q6_W_vshuff_VVR(none, both, -1));
          V *y = out + k * 16 + i * 2 + m * 2 + q;
          y[0] = high;
          y[12 * 16] = Q6_Vh_vadd_VhVh(at, offset);
        }
      }
    }
  }
}
static void stem_norm_task(const Job *j, int w, int t) {  // site tile t of x: norm, then the scale of the residual
  V *x = M.x + t * 8 * 16;
  const V sign = SIGN;
  const V *scale = j->q;
  (void)w;
  for (int i = 0; i < 8 * 16; i++) x[i] = XOR(x[i], sign);
  norm_tile(x, x, 8, j->p, ((const NormParams *)j->p)->fi, 0, 0, 0);
  for (int c = 0; c < 8; c++) {
    const V a = scale[2 * c], b = scale[2 * c + 1];
    for (int i = 0; i < 16; i++) x[c * 16 + i] = Q6_Vh_vadd_VhVh_sat(Q6_Vh_vmpy_VhVh_s1_rnd_sat(x[c * 16 + i], a), b);
  }
}
static void stem(void) {
  const NormParams *p = take(128 + 16 * 128);
  const V *scale = take(16 * 128);
  M.x = M.base;
  V *in = M.x + 1024 * KB;
  int last = -1, made[18];
  Job j = {.z = in};
  for (int b = 0; b < 2; b++) {
    j.band = b;
    j.z = in + b % 2 * 192 * KB;
    made[b] = post(pixels_task, &j, 4, 0, 0, 0, -1);
  }
  Job n = {.p = p, .q = scale};
  for (int b = 0; b < 16; b++) {
    finish(made[b]);
    const Place q = {
        .in = (uint8_t *)(in + b % 2 * 192 * KB), .in_stride = 24 * 2048, .out = (uint8_t *)(M.x + b * 64 * KB), .tile_stride = 2048, .site_stride = 8 * 2048};
    product(&q, 24, 8, 4);
    if (b + 2 < 16) {
      j.band = b + 2;
      j.z = in + b % 2 * 192 * KB;
      made[b + 2] = post(pixels_task, &j, 4, 0, 0, 0, -1);
    }
  }
  last = post(stem_norm_task, &n, 64, 0, 0, 0, -1);
  finish(last);
  mark();
}

// ***** downsampling *****
static void norm_x_task(const Job *j, int w, int t) {
  V *x = M.x + t * j->tiles * 16;
  norm_tile(x, x, j->tiles, j->p, ((const NormParams *)j->p)->fi, 0, 0, 0);
  (void)w;
}
// 2 x 2 sites become 4 times the channels: [row][column][channel tile]. Then the low parts. height and width: of the input
static void patches_task(const Job *j, int w, int t) {  // hidden: tiles per site, 8 * nc with the low parts
  const V sign = SIGN;
  const int nc = j->tiles, wo = j->width / 2, T = j->band * j->sites + t, low = j->hidden > 4 * nc;
  V *out = j->z + t * j->hidden * 16;
  (void)w;
  for (int ky = 0; ky < 2; ky++)
    for (int c = 0; c < nc; c++) {
      V *y0 = out + (2 * ky * nc + c) * 16, *y1 = y0 + nc * 16;
      for (int i = 0; i < 16; i++) {
        const int g = T * 32 + 2 * i, s = ((2 * (g / wo) + ky) * j->width + 2 * (g % wo)) / 2;
        const V a = M.x[((s >> 4) * nc + c) * 16 + (s & 15)], b = M.x[(((s + 1) >> 4) * nc + c) * 16 + ((s + 1) & 15)];
        const V e = Q6_Vh_vshuffe_VhVh(b, a), o = Q6_Vh_vshuffo_VhVh(b, a);
        y0[i] = XOR(e, sign);
        y1[i] = XOR(o, sign);
        if (low) {
          y0[4 * nc * 16 + i] = XOR(low_part(e), sign);
          y1[4 * nc * 16 + i] = XOR(low_part(o), sign);
        }
      }
    }
}
static void flip_task(const Job *j, int w, int t) {
  const V sign = SIGN;
  const V *a = j->b + t * j->n * 16;
  V *x = j->x + t * j->n * 16;
  for (int i = 0; i < j->n * 16; i++) x[i] = XOR(a[i], sign);
  (void)w;
}
static void downsample(int stage) {  // to this stage
  const int nc = 4 << stage, height = 64 >> stage, width = 128 >> stage, sites = stage == 3 ? 1 : 4, bands = stage == 1 ? 4 : 1,
            inputs = stage == 3 ? 4 * nc : 8 * nc;  // the last one has 8-bit weights: it is the largest
  const NormParams *p = take(128 + 2 * nc * 128);
  Job j = {.p = p, .tiles = nc, .height = height, .width = width, .sites = sites, .n = 2 * nc, .hidden = inputs};
  int last = post(norm_x_task, &j, height * width / 32, 0, 0, 0, -1);
  V *in = M.x + height * width * nc / 2, *out = bands > 1 ? in + sites * inputs * 16 : M.x;
  for (int b = 0; b < bands; b++) {
    j.band = b;
    j.z = in;
    finish(post(patches_task, &j, sites, 0, 0, 0, last));
    const Place q = {.in = (uint8_t *)in, .in_stride = inputs * 2048, .out = (uint8_t *)out, .tile_stride = 2048, .site_stride = 2 * nc * 2048};
    product(&q, inputs, 2 * nc, sites);
    j.b = out;
    j.x = M.x + b * sites * 2 * nc * 16;
    last = post(flip_task, &j, sites, 0, 0, 0, -1);
    if (b + 1 < bands) finish(last);
  }
  finish(last);
  mark();
}

// ***** blocks *****
static const BlockParams *block_params(int nc, const NormParams **norm, const V **filters) {
  const BlockParams *p = take(128 + 4 * nc * sizeof(GeluTile));
  *norm = take(128 + 2 * nc * 128);
  *filters = take(nc * FILTER * 128);
  return p;
}
static void plan(int nc, int x_sites, int z_sites, int h_sites) {  // VTCM for a stage. sites: tiles of 32
  M.x = M.base;
  M.z = M.x + x_sites * nc * 16;
  M.h = M.z + z_sites * nc * 16;
  M.b = M.h + h_sites * 4 * nc * 16;
  scratch[0] = M.b + RING_B * h_sites * 16;
  scratch[1] = scratch[0] + SCRATCH;
  M.fi = scratch[1] + SCRATCH;
}
// The first two stages in bands of 128 sites. The filtered tensor has room for four bands. While the engine works on one band, the vector threads filter later
// ones, also of the next block: a filter needs the sum of the block before in the rows around its band, and a sum must wait for the filters that still read the
// old rows.
static void banded_stage(int s, int first) {
  const int nc = 8 << s, height = 32 >> s, width = 64 >> s, bands = s ? 4 : 16, rows = height / bands, reach = s ? 1 : 2, ahead = s ? 3 : 4, hidden = 4 * nc,
            all = 3 * bands, two = !s;
  const BlockParams *p[3];
  const NormParams *n[3];
  const V *f[3];
  int filtered[64], ready[64], summed[64], last = -1;
  for (int b = 0; b < 3; b++) p[b] = block_params(nc, &n[b], &f[b]);
  plan(nc, height * width / 32, 16, 4);
  V *low = M.fi;
  for (int made = 0, B = 0; B < all; B++) {
    const int k = B / bands, b = B % bands;
#define AHEAD(limit)                                                                                                                                   \
  for (; made < all && made <= (limit); made++) {                                                                                                      \
    const int c = made % bands, before = c + reach < bands ? c + reach : bands - 1;                                                                    \
    Job d = {.z = M.z + made % 4 * 4 * nc * 16, .q = f[made / bands], .tiles = nc, .n = nc, .height = height, .width = width, .band = c, .per = rows}; \
    filtered[made] = post(filter_task, &d, nc, 0, 0, 0, made >= bands ? summed[made - c - bands + before] : -1);                                       \
    d.p = n[made / bands];                                                                                                                             \
    d.q = 0;                                                                                                                                           \
    ready[made] = post(norm_task, &d, 4, 0, 0, 0, filtered[made]);                                                                                     \
  }
    if (!B) AHEAD(3 < bands - 1 ? 3 : bands - 1);
    finish(ready[B]);
    Job g = {.h = M.h, .p = p[k], .q = low, .hidden = hidden, .sites = 4, .per = 4};
    const int smooth = post(two ? gelu2_task : gelu_task, &g, nc, 1, tiles_done + 4, 4, -1);
    Place one = {
        .in = (uint8_t *)(M.z + B % 4 * 4 * nc * 16), .in_stride = nc * 2048, .out = (uint8_t *)M.h, .tile_stride = 2048, .site_stride = hidden * 2048};
    Place sum = {
        .in = (uint8_t *)M.h, .in_stride = hidden * 2048, .out = (uint8_t *)M.b, .tile_stride = 4 * 2048, .site_stride = 2048, .ring = RING_B, .busy = busy};
    if (two) {
      one.low = sum.low = (uint8_t *)low;
      one.low_ring = sum.low_ring = LOWS;
      one.low_busy = sum.low_busy = low_busy;
    }
    product(&one, nc, hidden, 4);
    Job u = {.x = M.x + b * 4 * nc * 16, .b = M.b, .q = low, .sites = 4, .tiles = nc};
    last = summed[B] = post(two ? update2_task : update_task, &u, nc, 1, tiles_done + 1, 1, filtered[b + reach < bands ? B + reach : B - b + bands - 1]);
    const int stop = tap_at == first + k + 1;
    if (!stop || B + ahead < (k + 1) * bands) AHEAD(B + ahead);
    finish(smooth);
    product(&sum, hidden, nc, 4);
    if (b == bands - 1) {
      if (stop) finish(last);
      mark();
      if (stop) return;
    }
  }
  finish(last);
#undef AHEAD
}
static int stage(int s, int step) {  // returns the number of steps, or -1 at the tap
  const int nc = 8 << s, hidden = 4 * nc, height = 32 >> s, width = 64 >> s, sites = height * width / 32;
  static const int count[4] = {3, 3, 27, 3};
  const BlockParams *p;
  const NormParams *n, *nn;
  const V *f;
  const uint8_t *here = cursor;
  block_params(nc, &n, &f);
  cursor = here;
  plan(nc, sites, sites, sites);
  Job j = {.z = M.z, .q = f, .tiles = nc, .n = nc, .height = height, .width = width};
  int ready = post(filter_task, &j, nc, 0, 0, 0, -1);
  for (int b = 0; b < count[s]; b++) {
    p = block_params(nc, &n, &f);
    const V *next = 0;
    Job c = {.z = M.fi, .p = n->fi, .n = 2 * nc};
    ready = post(params_task, &c, 1, 0, 0, 0, ready);
    j = (Job){.z = M.z, .p = n, .q = M.fi, .tiles = nc, .n = nc};
    ready = post(norm_task, &j, sites, 0, 0, 0, ready);
    if (b + 1 < count[s]) {
      here = cursor;
      block_params(nc, &nn, &next);
      cursor = here;
      fetch(next, 2 * FILTER * 128);
    }
    finish(ready);
    if (tap_at == step + b + 1 && tap_what == 1) return -1;
    Job g = {.h = M.h, .p = p, .hidden = hidden, .sites = sites, .per = s == 3 ? 8 : 4};
    const int smooth = post(gelu_task, &g, hidden / g.per, 1, tiles_done + g.per, g.per, -1);
    const Place one = {.in = (uint8_t *)M.z, .in_stride = nc * 2048, .out = (uint8_t *)M.h, .tile_stride = 2048, .site_stride = hidden * 2048};
    product(&one, nc, hidden, sites);
    // The vector threads add the result to x, and filter x for the next block.
    Job u = {.x = M.x, .z = M.z, .b = M.b, .q = next, .sites = sites, .tiles = nc, .n = nc, .height = height, .width = width};
    ready = post(next ? update_filter_task : update_task, &u, nc, 1, tiles_done + 1, 1, -1);
    finish(smooth);
    if (tap_at == step + b + 1 && tap_what == 2) {
      ADD(tiles_done, 1 << 20);
      finish(ready);
      return -1;
    }
    const Place two = {.in = (uint8_t *)M.h,
                       .in_stride = hidden * 2048,
                       .out = (uint8_t *)M.b,
                       .tile_stride = sites * 2048,
                       .site_stride = 2048,
                       .ring = RING_B,
                       .busy = busy};
    product(&two, hidden, nc, sites);
    if (tap_at == step + b + 1) {
      finish(ready);
      return -1;
    }
    mark();
  }
  finish(ready);
  return step + count[s];
}
// Returns the 32 x 512 features as codes of the matrix engine, or 0 at the tap.
static V *vision(void) {
  stem();
  if (tap_at == 100) return 0;
  banded_stage(0, 0);
  if (tap_at >= 1 && tap_at <= 3) return 0;
  int step = 3;
  for (int s = 1; s < 4; s++) {
    downsample(s);
    if (tap_at == 100 + s) return 0;
    if (s == 1) {
      stream_grow(1);
      banded_stage(1, step);
      step = tap_at > 3 && tap_at <= 6 ? -1 : 6;
    } else step = stage(s, step);
    if (step < 0) return 0;
  }
  const NormParams *p = take(128 + 128 * 128);
  M.z = M.x + 128 * KB;
  V *out = M.z + 256 * KB;
  Job c = {.z = M.z, .p = M.x, .n = 64 * 16};
  int ready = post(params_task, &c, 1, 0, 0, 0, -1);
  Job j = {.z = M.z, .p = p, .q = 0, .tiles = 64, .n = 128};
  finish(post(norm_task, &j, 1, 0, 0, 0, ready));
  const Place q = {.in = (uint8_t *)M.z, .in_stride = 128 * 2048, .out = (uint8_t *)out, .tile_stride = 2048, .site_stride = 0};
  product(&q, 128, 16, 1);
  mark();
  return out;
}
