// One HMX operation on caller data: activation tiles, weight tiles, bias words -> output tile.
#include "../dsp/kernels.h"
#include "HAP_compute_res.h"
#include "HAP_power.h"
typedef unsigned long long Handle;
typedef union { struct { void *p; unsigned n; } b; Handle h; } Arg;
extern int qurt_hvx_lock(int), qurt_hvx_unlock(void);
int probe_invoke(Handle h, unsigned sc, Arg *a) {
  unsigned method = (sc >> 24) & 31, ins = (sc >> 16) & 255; (void)h;
  if (method == 0) { if (((sc >> 8) & 255) && a && a[ins].b.n >= 8) *(Handle *)a[ins].b.p = 1; return 0; }
  if (method == 1) return 0;
  void *context = HAP_utils_create_context(); HAP_power_request_t r = {0};
  r.type = HAP_power_set_HVX; r.hvx.power_up = 1; HAP_power_set(context, &r);
  memset(&r, 0, sizeof(r)); r.type = HAP_power_set_HMX; r.hmx.power_up = 1; HAP_power_set(context, &r);
  compute_res_attr_t attr; unsigned size = 0; void *base = 0;
  HAP_compute_res_attr_init(&attr); HAP_compute_res_attr_set_hmx_param(&attr, 1); HAP_compute_res_attr_set_vtcm_param_v2(&attr, 1 << 20, 1 << 20, 1 << 20);
  unsigned id = HAP_compute_res_acquire(&attr, 100000); if (!id) return 2;
  HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &base, &size);
  qurt_hvx_lock(1); HAP_compute_res_hmx_lock(id);
  uint8_t *act = base, *w = act + (256 << 10), *b = w + (256 << 10), *y = b + 4096;
  for (unsigned i = 0; i < a[0].b.n / 128; i++) ((volatile V *)act)[i] = ((V *)a[0].b.p)[i];
  for (unsigned i = 0; i < a[1].b.n / 128; i++) ((volatile V *)w)[i] = ((V *)a[1].b.p)[i];
  // Each set of 256 bias bytes gives one output tile.
  for (unsigned n = 0; n < a[2].b.n / 256; n++) {
    ((volatile V *)b)[0] = ((V *)a[2].b.p)[2 * n]; ((volatile V *)b)[1] = ((V *)a[2].b.p)[2 * n + 1];
    hmx_bias(b); hmx_dot(act, w, y, a[0].b.n - 1); __asm__ volatile("{ syncht }");
    for (int i = 0; i < 16; i++) ((V *)a[3].b.p)[n * 16 + i] = ((volatile V *)y)[i];
  }
  HAP_compute_res_hmx_unlock(id); qurt_hvx_unlock(); HAP_compute_res_release(id); HAP_power_destroy(context); HAP_utils_destroy_context(context);
  return 0;
}
