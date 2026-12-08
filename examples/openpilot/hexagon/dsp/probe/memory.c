// Compare ways to copy weights from DDR to VTCM.
#include "../dsp/kernels.h"
#include "HAP_compute_res.h"
#include "HAP_power.h"
typedef unsigned long long Handle;
typedef union { struct { void *p; unsigned n; } b; Handle h; } Arg;
extern int qurt_hvx_lock(int), qurt_hvx_unlock(void), qurt_mem_cache_clean(unsigned, unsigned, int, int);
extern Handle HAP_perf_get_time_us(void);
extern void *memalign(unsigned, unsigned); extern void free(void *);
typedef unsigned Thread;
extern int pthread_create(Thread *, const void *, void *(*)(void *), void *), pthread_join(Thread, void **);
enum { MB = 1 << 20, TOTAL = 16 * MB };
static V *ddr, *vtcm;
static void copy(V *dst, const V *src, int count, int ahead, int block) {
  for (int i = 0; i < count; i += 16) {
    if (!(i & (block - 1)) && i + ahead + block <= count) Q6_l2fetch_AP((void *)(src + i + ahead), ((uint64_t)128 << 32) | (128u << 16) | block);
    V *d = dst + (i & 4095); const V *s = src + i;
    V a0 = s[0], a1 = s[1], a2 = s[2], a3 = s[3], a4 = s[4], a5 = s[5], a6 = s[6], a7 = s[7];
    d[0] = a0; d[1] = a1; d[2] = a2; d[3] = a3; d[4] = a4; d[5] = a5; d[6] = a6; d[7] = a7;
    a0 = s[8]; a1 = s[9]; a2 = s[10]; a3 = s[11]; a4 = s[12]; a5 = s[13]; a6 = s[14]; a7 = s[15];
    d[8] = a0; d[9] = a1; d[10] = a2; d[11] = a3; d[12] = a4; d[13] = a5; d[14] = a6; d[15] = a7;
  }
}
static int ahead2, block2;
static void *second(void *p) { (void)p; qurt_hvx_lock(1); copy(vtcm + 4096, ddr + TOTAL / 256, TOTAL / 256, ahead2, block2); qurt_hvx_unlock(); return 0; }
typedef struct { uint32_t next, control, src, dst; } Dma;
static Dma chain[256] __attribute__((aligned(64)));
static int dma(int count, unsigned bytes, unsigned flags) {
  for (int i = 0; i < count; i++) chain[i] = (Dma){i + 1 < count ? (uint32_t)(uintptr_t)&chain[i + 1] : 0, bytes | flags, (uint32_t)(uintptr_t)ddr + i * bytes, (uint32_t)(uintptr_t)vtcm + (i * bytes) % MB};
  for (int i = 0; i < count; i += 4) __asm__ volatile("dccleaninva(%0)" : : "r"(&chain[i]) : "memory");
  __asm__ volatile("{ syncht }\n{ release(%0):at }" : : "r"(&chain[0]) : "memory");
  __asm__ volatile("dmstart(%0)" : : "r"(&chain[0]) : "memory");
  unsigned s; __asm__ volatile("%0=dmwait" : "=r"(s) : : "memory");
  return s;
}
int probe_invoke(Handle h, unsigned sc, Arg *a) {
  unsigned method = (sc >> 24) & 31, ins = (sc >> 16) & 255; (void)h;
  if (method == 0) { if (((sc >> 8) & 255) && a && a[ins].b.n >= 8) *(Handle *)a[ins].b.p = 1; return 0; }
  if (method == 1) return 0;
  unsigned *out = a[1].b.p; int which = *(int *)a[0].b.p, k = 0;
  qurt_hvx_lock(1);
  void *c = HAP_utils_create_context(); HAP_power_request_t r = {0};
  r.type = HAP_power_set_DCVS_v3; r.dcvs_v3.set_dcvs_enable = 1; r.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE; r.dcvs_v3.set_latency = 1; r.dcvs_v3.latency = 100;
  r.dcvs_v3.set_core_params = r.dcvs_v3.set_bus_params = 1;
  r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner = r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
  r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner = r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
  HAP_power_set(c, &r); memset(&r, 0, sizeof(r)); r.type = HAP_power_set_HVX; r.hvx.power_up = 1; HAP_power_set(c, &r);
  compute_res_attr_t attr; unsigned size = 0; void *base = 0;
  HAP_compute_res_attr_init(&attr); HAP_compute_res_attr_set_vtcm_param_v2(&attr, 2 * MB, 2 * MB, 2 * MB);
  unsigned id = HAP_compute_res_acquire(&attr, 100000); HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &base, &size); vtcm = base;
  ddr = memalign(4096, TOTAL); if (!ddr || !id) return 4;
  for (int i = 0; i < TOTAL / 128; i++) ddr[i] = Q6_V_vsplat_R(i * 0x01010101 + 7);
  for (int i = 0; i < TOTAL; i += 64) __asm__ volatile("dccleaninva(%0)" : : "r"((char *)ddr + i) : "memory");
#define TIME(...) do { Handle t = HAP_perf_get_time_us(); __VA_ARGS__; __asm__ volatile("{ syncht }"); out[k++] = HAP_perf_get_time_us() - t; } while (0)
  if (which == 0) {
    static const int sets[][2] = {{64, 64}, {128, 64}, {256, 64}, {256, 128}, {512, 128}, {384, 192}};
    for (int i = 0; i < 6; i++) TIME(copy(vtcm, ddr, TOTAL / 128, sets[i][0], sets[i][1] == 192 ? 128 : sets[i][1]));
    for (int i = 0; i < 2; i++) { Thread other; ahead2 = sets[i][0]; block2 = sets[i][1]; TIME(pthread_create(&other, 0, second, 0); copy(vtcm, ddr, TOTAL / 256, ahead2, block2); pthread_join(other, 0)); }
  } else {
    unsigned s = 0;
    TIME(s = dma(16, 65536, which == 1 ? 0 : which == 2 ? 1u << 29 : (1u << 29) | (1u << 28))); out[k++] = s;
    unsigned bad = 0; for (int i = 0; i < 65536 / 128; i++) bad += ((unsigned *)(vtcm + 7680 + i))[3] != ((unsigned *)(ddr + 7680 + i))[3]; out[k++] = bad;
    TIME(s = dma(256, 65536, which == 1 ? 0 : which == 2 ? 1u << 29 : (1u << 29) | (1u << 28))); out[k++] = s;
  }
  free(ddr); HAP_compute_res_release(id); HAP_power_destroy(c); HAP_utils_destroy_context(c); qurt_hvx_unlock();
  return 0;
}
