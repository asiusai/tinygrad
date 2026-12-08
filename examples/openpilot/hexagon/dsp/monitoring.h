// The driver monitoring model. compile_npu.py writes the sections in the order of the calls below.
// Rows have padded widths of 192, 96, 48, 24 and 12 sites. The sites behind the real width have no meaning.
#pragma once
enum { DM_OUTPUTS = 553, DM_WIDTH = 1440, DM_HEIGHT = 960, LINE = 12 };        // LINE: vectors per image line
// columns: the camera pixel of each pixel, minus the base of its vector. rows: the camera line of each line, or -1 outside of the image.
typedef struct { uint8_t columns[LINE * 128]; int base[LINE], rows[DM_HEIGHT], stop, stride; float calibration[3]; } Camera;
static struct { uint8_t *model, *layers; unsigned size, loaded; const float *params; const V *gelu; const uint8_t *chunks; const uint32_t *sizes; int count; } D;

// ***** first layer *****
static struct { const Camera *camera; const uint8_t *image; V *lines, *columns; int y; } patch;
static V *line_of(int row) { return patch.lines + row % 16 * (LINE + 1) + 1; }    // one vector on the left for the border
// One line of the scaled image. Each vector reads at most 128 camera pixels.
static __attribute__((noinline)) void scale_line(int row) {
  const Camera *c = patch.camera;
  V *out = line_of(row);
  if (c->rows[row] < 0) { for (int i = 0; i < LINE; i++) out[i] = Q6_Vb_vsplat_R(16); return; }
  const uint8_t *in = patch.image + c->rows[row] * c->stride;
  for (int i = 0; i < LINE; i++) {
    const V index = ((const V *)c->columns)[i], t = Q6_Vb_vshuff_Vb(*(const HVX_UVector *)(in + c->base[i]));
    V x = Q6_Vb_vlut32_VbVbR(index, t, 0);
    x = Q6_Vb_vlut32or_VbVbVbR(x, index, t, 1); x = Q6_Vb_vlut32or_VbVbVbR(x, index, t, 2); out[i] = Q6_Vb_vlut32or_VbVbVbR(x, index, t, 3);
  }
}
// Input columns of one output row: site x sees the pixels 8x-4..8x+11 of 12 lines. Part i: 4 lines, and the first or the last 8 pixels. Code = pixel << 8.
static __attribute__((noinline)) void patch_part(int worker, int i) {
  const V none = Q6_V_vzero();
  const int first = 8 * patch.y - 4 + i % 3 * 4;
  V *out = patch.columns;
  for (int v = 0; v < LINE; v++) {
    V x[4];
    for (int r = 0; r < 4; r++) {
      if (first + r < 0) { x[r] = none; continue; }
      const V *l = line_of(first + r) + v;
      x[r] = i < 3 ? Q6_V_vlalign_VVR(l[0], l[-1], 4) : Q6_V_valign_VVR(v + 1 < LINE ? l[1] : none, l[0], 4);
    }
    // Bytes [site][pixel] of 4 lines to [site pair][line][pixel][site]
    VV a = Q6_W_vshuff_VVR(x[1], x[0], 15), b = Q6_W_vshuff_VVR(x[3], x[2], 15);
    a = Q6_W_vshuff_VVR(Q6_V_hi_W(a), Q6_V_lo_W(a), 1); b = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_lo_W(b), 1);
    a = Q6_W_vshuff_VVR(Q6_V_hi_W(a), Q6_V_lo_W(a), -16); b = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_lo_W(b), -16);
    const VV c = Q6_W_vshuff_VVR(Q6_V_lo_W(b), Q6_V_lo_W(a), -32), d = Q6_W_vshuff_VVR(Q6_V_hi_W(b), Q6_V_hi_W(a), -32);
    const V u[4] = {Q6_V_lo_W(c), Q6_V_hi_W(c), Q6_V_lo_W(d), Q6_V_hi_W(d)};
    V *o = out + (v / 2 * 6 + i) * 16 + v % 2 * 8;
    for (int p = 0; p < 4; p++) { VV w = Q6_W_vshuff_VVR(u[p], none, -1); o[2 * p] = Q6_V_lo_W(w); o[2 * p + 1] = Q6_V_hi_W(w); }
  }
  (void)worker;
}
static void first_layer(const Camera *camera, const uint8_t *image, V *out, V *space) {
  const V *bias = section(4), *w = section(6 * 16);
  // HMX tiles start at 2 KB boundaries: weights, the scratch tile, input columns.
  V *wv = (V *)(((uintptr_t)space + 2047) & ~2047u);
  scratch = wv + 6 * 16; patch.columns = scratch + 16;
  V *bv = patch.columns + 6 * 6 * 16; patch.lines = bv + 4;
  load(wv, w, 6 * 16); load(bv, bias, 4);
  patch.camera = camera; patch.image = image;
  for (int i = 0; i < 16; i++) patch.lines[i * (LINE + 1)] = Q6_V_vzero();
  for (int y = 0; y < 120; y++) {
    // Row y needs the lines 8y-4..8y+7. Row y-1 made all lines before 8y.
    patch.y = y;
    const int *next = camera->rows + 8 * y + 8; int last = 7;
    if (y < 119) { while (last && next[last] < 0) last--; if (next[0] >= 0) Q6_l2fetch_AP((void *)(image + next[0] * camera->stride), ((uint64_t)camera->stride << 32) | ((unsigned)camera->stride << 16) | (next[last] - next[0] + 1)); }
    for (int i = 0; i < 8; i++) scale_line(8 * y + i);
    together(patch_part, 6);
    pointwise(patch.columns, (const uint8_t *)wv, (const uint32_t *)bv, 0, out + y * 6 * 16, scratch, 6, 6, 1);
  }
}

// ***** 3 x 3 filters, stride 2, 32 input channels *****
static struct { const V *in; V *columns; V pad; int y, rows, width; } filter;       // width: input sites per row
static __attribute__((noinline)) void filter_part(int worker, int j) {
  const int columns = filter.width / 2, dy = j / 3, dx = j % 3;
  const V pad = filter.pad;
  for (int r = 0, at = 0; r < filter.rows; r++) {
    const int row = 2 * (filter.y + r) + dy - 1, first = row * columns;
    for (int p = 0; p < columns / 2; p++, at++) {
      const int q = first + 2 * p - (dx == 0);
      const V a = row < 0 || (dx == 0 && p == 0) ? pad : filter.in[q], b = row < 0 ? pad : filter.in[q + 1];
      filter.columns[(at / 16 * 9 + j) * 16 + at % 16] = dx == 1 ? Q6_Vh_vshuffe_VhVh(b, a) : Q6_Vh_vshuffo_VhVh(b, a);
    }
  }
  (void)worker;
}
static void filter3(const V *in, V *out, int height, int width, int out_tiles, int rows, V *space) {
  static V pad;
  pad = *section(1);
  const V *bias = section(out_tiles * 4), *w = section(10 * out_tiles * 16);
  const int tiles = rows * width / 2 / 32;
  V *wv = (V *)(((uintptr_t)space + 2047) & ~2047u);
  scratch = wv + 10 * out_tiles * 16; filter.columns = scratch + 16;
  V *bv = filter.columns + tiles * 9 * 16;
  load(wv, w, 10 * out_tiles * 16); load(bv, bias, out_tiles * 4);
  filter.in = in; filter.pad = pad; filter.width = width; filter.rows = rows;
  for (int y = 0; y < height / 2; y += rows) {
    filter.y = y;
    together(filter_part, 9);
    pointwise(filter.columns, (const uint8_t *)wv, (const uint32_t *)bv, 0, out + y / rows * tiles * out_tiles * 16, scratch, tiles, 9, out_tiles);
  }
}

// ***** layers with padded rows *****
// Write the code of zero behind the real width. taps / 2 sites are enough.
static void border(V *x, int height, int width, int padded, int channel_tiles, int taps) {
  if (width == padded) return;
  const V even = Q6_V_vsplat_R(0xffff), odd = Q6_V_vsplat_R(0xffff0000), sign = SIGN;
  for (int c = 0; c < channel_tiles; c++) {
    const V zero = Q6_V_vxor_VV(((const DepthwiseChannels *)job.channels)[c].pad, sign);
    for (int y = 0; y < height; y++) for (int s = width / 2; s <= (width - 1 + taps / 2) / 2 && s < padded / 2; s++) {
      const int at = y * padded / 2 + s; V *v = x + (at / 16 * channel_tiles + c) * 16 + at % 16;
      *v = s == width / 2 && width % 2 ? Q6_V_vor_VV(Q6_V_vand_VV(*v, even), Q6_V_vand_VV(zero, odd)) : zero;
    }
  }
}
static __attribute__((noinline)) void depthwise5(const V *s, V *d, const V *w, const DepthwiseChannels *c, V *l, int h, int wd, int n, int r0, int r1) { depthwise(s, d, w, c, l, h, wd, n, 1, 5, r0, r1); }
static __attribute__((noinline)) void strided5(int worker, int o) { strided(job.in, job.out, job.height, job.width, job.channel_tiles, 1, 5, o); (void)worker; }
static void rows_part(int worker, int i) {
  V *line = scratch + 16 + 128 * worker;
  const int end = 2 * i + 2 < job.height ? 2 * i + 2 : job.height;
  if (job.taps == 5) depthwise5(job.in, job.out, job.weights, job.channels, line, job.height, job.width, job.channel_tiles, 2 * i, end);
  else depthwise3(job.in, job.out, job.weights, job.channels, line, job.height, job.width, job.channel_tiles, 1, 2 * i, end);
}
static void filter_channels(V *in, V *out, int height, int width, int padded, int channel_tiles, int taps, int stride) {
  job.in = in; job.out = out; job.height = height; job.width = padded; job.channel_tiles = channel_tiles; job.times = 1; job.taps = taps;
  job.channels = local(channel_tiles * 3, 0); job.weights = local(channel_tiles * taps * (taps + 1), channel_tiles * 3);
  border(in, height, width, padded, channel_tiles, taps);
  if (stride == 2) together(taps == 5 ? strided5 : strided3, channel_tiles); else together(rows_part, (height + 1) / 2);
}
static void gelu_sites(int worker, int i) {
  const int n = job.tiles, from = n * i / 8, to = n * (i + 1) / 8;
  gelu(job.in + from * job.channel_tiles * 16, job.out + from * job.channel_tiles * 16, table, job.channels, to - from, job.channel_tiles, 0, job.channel_tiles);
  (void)worker;
}
static void activate_wide(V *x, int tiles, int channel_tiles) {      // few channels on many sites
  job.in = job.out = x; job.channels = local(channel_tiles * 5, 0); job.tiles = tiles; job.channel_tiles = channel_tiles;
  together(gelu_sites, 8);
}

// Returns the last tensor: 960 channels on 96 sites.
static __attribute__((noinline)) V *monitoring_layers(const Camera *camera, const uint8_t *image, int stop, int *vectors) {
  int step = 0;
  cursor = D.layers;
  { const V *t = section(3); static V copy[3]; for (int i = 0; i < 3; i++) copy[i] = t[i]; table = copy; }
  V *const m = S.vtcm, *a = m, *b = m + 11520;
  first_layer(camera, image, a, b); weights = b; STEP(a, 11520);
  activate_wide(a, 720, 1); STEP(a, 11520);
  filter3(a, b, 120, 192, 1, 1, b + 2880); weights = b + 2880; STEP(b, 2880);
  activate_wide(b, 180, 1); STEP(b, 2880);
  V *const top = m + 12288;
  scratch = m + 2880; weights = scratch + SCRATCH;
  pw(b, 0, a, 180, 1, 1); STEP(a, 2880); weights = top;
  activate_wide(a, 180, 1); STEP(a, 2880);
  b = m + 2880; filter3(a, b, 60, 96, 3, 2, top); weights = top; STEP(b, 2160);
  activate_wide(b, 45, 3); STEP(b, 2160);
  scratch = m + 11520; weights = scratch + SCRATCH;
  V *x = m, *next = m + 9600;
  pw(b, 0, x, 45, 3, 2); STEP(x, 1440); activate_wide(x, 45, 2); STEP(x, 1440);
  // Blocks. Filters: taps, or 0.
  static const struct { uint8_t start, wide, middle, stride, out, residual; } blocks[12] = {
    {5, 6, 5, 2, 3, 0}, {0, 6, 3, 1, 3, 1}, {0, 6, 3, 1, 3, 1}, {0, 6, 3, 1, 3, 1}, {0, 6, 3, 1, 3, 1}, {3, 12, 0, 1, 3, 1},
    {3, 18, 3, 2, 4, 0}, {5, 16, 5, 1, 4, 1}, {0, 16, 5, 1, 4, 1}, {0, 12, 5, 1, 4, 1}, {0, 16, 3, 1, 4, 1}, {0, 16, 3, 1, 4, 1}};
  V *const start = m + 1440, *const wide_ = m + 2880, *const middle = m + 7200;      // 1440, 4320 and 2400 vectors
  int height = 30, width = 45, padded = 48, channels = 2;
  for (int i = 0; i < 12; i++) {
    int tiles = (height * padded + 31) / 32;
    V *y = x;
    if (blocks[i].start) { filter_channels(x, start, height, width, padded, channels, blocks[i].start, 1); y = start; STEP(y, tiles * channels * 16); }
    const int w = blocks[i].wide;
    pw(y, 0, wide_, tiles, channels, w); STEP(wide_, tiles * w * 16);
    activate(wide_, tiles, w); STEP(wide_, tiles * w * 16);
    y = wide_;
    if (blocks[i].middle) {
      filter_channels(wide_, middle, height, width, padded, w, blocks[i].middle, blocks[i].stride); y = middle;
      if (blocks[i].stride == 2) { height = (height + 1) / 2; width = (width + 1) / 2; padded /= 2; tiles = (height * padded + 31) / 32; }
      STEP(y, tiles * w * 16); activate(y, tiles, w); STEP(y, tiles * w * 16);
    }
    channels = blocks[i].out;
    pw(y, blocks[i].residual ? x : 0, next, tiles, w, channels); STEP(next, tiles * channels * 16);
    V *swap = x; x = next; next = swap;
  }
  pw(x, 0, wide_, 3, 4, 30); STEP(wide_, 3 * 30 * 16);
  activate(wide_, 3, 30); STEP(wide_, 3 * 30 * 16);
  *vectors = 3 * 30 * 16;
  return wide_;
}
static void monitoring_head(const V *codes, const float *calibration, float *out) {
  static float a[1280] __attribute__((aligned(128))), b[1280] __attribute__((aligned(128)));
  const V *steps = take_params(960), *zero = take_params(960), low = Q6_V_vsplat_R(0xffff);
  const float *angles = (const float *)take_params(32);
  for (int c = 0; c < 30; c++) {
    V s = Q6_V_vzero();
    for (int t = 0; t < 3; t++) for (int i = 0; i < 16; i++) { V v = codes[(t * 30 + c) * 16 + i]; s = Q6_Vw_vadd_VwVw(s, Q6_Vw_vadd_VwVw(Q6_V_vand_VV(v, low), Q6_Vuw_vlsr_VuwR(v, 16))); }
    // to_float is exact below 2^22. The sum can be larger: drop its last bit.
    s = Q6_Vw_vsub_VwVw(s, Q6_Vw_vsub_VwVw(maddf(zero[c], F(96.0f), F(MAGIC)), F(MAGIC)));
    ((V *)a)[c] = mulf(to_float(Q6_Vw_vasr_VwR(s, 1)), mulf(steps[c], F(2.0f)));
  }
  matrix(a, b, 1, 960, 1280); rectify((V *)b, 40, D.gelu);
  matrix(b, a, 1, 1280, 512);
  for (int i = 0; i < 512; i++) out[41 + i] = a[i];
  for (int i = 512; i < 576; i++) a[i] = i < 515 ? (calibration[i - 512] - angles[i - 512]) * angles[i - 509] : 0;
  matrix(a, b, 1, 576, 832); for (int i = 0; i < 26; i++) ((V *)b)[i] = POSITIVE(((V *)b)[i]);
  matrix(b, a, 1, 832, 544); for (int i = 0; i < 17; i++) ((V *)a)[i] = POSITIVE(((V *)a)[i]);
  ((V *)a)[17] = Q6_V_vzero();
  matrix(a, b, 1, 576, 320); for (int i = 0; i < 10; i++) ((V *)b)[i] = POSITIVE(((V *)b)[i]);
  matrix(b, a, 1, 320, 64);
  for (int i = 0; i < 41; i++) out[i] = a[i];
}

static int prepare_monitoring(void) {
  const uint32_t *h = (const uint32_t *)D.model;
  if (h[0] != 0x314d4448) return 6;
  uint8_t *p = D.model + 128;
  D.layers = p; p += h[1];
  D.gelu = (const V *)p + 4; p += h[2];          // the second curve
  D.params = (const float *)p; p += h[3];
  D.sizes = (const uint32_t *)p; D.count = h[4]; p += h[5];
  D.chunks = p;
  for (uint8_t *q = p; q < D.model + D.size; q += 32) __asm__ volatile("dccleaninva(%0)" : : "r"(q) : "memory");
  return 0;
}
// in: camera description, image. out: outputs or a tensor, times
static int run_monitoring(Arg *a) {
  static float out[DM_OUTPUTS + 32] __attribute__((aligned(128)));
  static Camera camera __attribute__((aligned(128)));
  if (a[0].b.n != sizeof(camera)) return 7;
  memcpy(&camera, a[0].b.p, sizeof(camera));
  int vectors = 0;
  timing = a[3].b.p; timed = 0;
  HAP_compute_res_hmx_lock(S.grant);
  clock0 = HAP_perf_get_time_us();
  team_start();
  V *r = monitoring_layers(&camera, a[1].b.p, camera.stop, &vectors);
  team_stop(); mark();
  if (!camera.stop) {
    params = D.params; engine = S.vtcm + 12288 + 1024; stream.vtcm = (uint8_t *)S.vtcm;
    static V last[3 * 30 * 16];                  // the weight stream uses the memory of the tensor
    for (int i = 0; i < 3 * 30 * 16; i++) last[i] = r[i];
    stream_start(D.chunks, D.sizes, D.count);
    monitoring_head(last, camera.calibration, out); mark();
    r = (V *)out; vectors = DM_OUTPUTS * 4 / 128 + 1;
  }
  HAP_compute_res_hmx_unlock(S.grant);
  const unsigned n = vectors * 128 < a[2].b.n ? vectors * 128 : a[2].b.n; memcpy(a[2].b.p, r, n);
  return camera.stop || stream.used == stream.count ? 0 : 5;
}
