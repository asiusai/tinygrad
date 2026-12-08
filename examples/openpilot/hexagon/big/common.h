#pragma once
#include "kernels.h"
#include "HAP_compute_res.h"
#include "HAP_power.h"
typedef unsigned long long Handle;
typedef union {
  struct {
    void *p;
    unsigned n;
  } b;
  Handle h;
} Arg;
extern int qurt_hvx_lock(int), qurt_hvx_unlock(void);
extern Handle HAP_perf_get_time_us(void);
extern void *memalign(unsigned, unsigned);
extern void free(void *);
typedef unsigned Thread;
static struct {
  void *power;
  unsigned grant;
  uint8_t *vtcm;
  unsigned size;
} E_;
// The vector unit, the matrix engine and VTCM (fast memory), at the highest clocks
static int open_engine(unsigned vtcm) {
  HAP_power_request_t r = {0};
  E_.power = HAP_utils_create_context();
  r.type = HAP_power_set_DCVS_v3;
  r.dcvs_v3.set_dcvs_enable = 1;
  r.dcvs_v3.dcvs_option = HAP_DCVS_V2_PERFORMANCE_MODE;
  r.dcvs_v3.set_latency = 1;
  r.dcvs_v3.latency = 100;
  r.dcvs_v3.set_core_params = r.dcvs_v3.set_bus_params = 1;
  r.dcvs_v3.core_params.min_corner = r.dcvs_v3.core_params.max_corner = r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
  r.dcvs_v3.bus_params.min_corner = r.dcvs_v3.bus_params.max_corner = r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
  int rc = HAP_power_set(E_.power, &r);
  memset(&r, 0, sizeof(r));
  r.type = HAP_power_set_HVX;
  r.hvx.power_up = 1;
  rc |= HAP_power_set(E_.power, &r);
  memset(&r, 0, sizeof(r));
  r.type = HAP_power_set_HMX;
  r.hmx.power_up = 1;
  rc |= HAP_power_set(E_.power, &r);
  compute_res_attr_t a;
  void *base = 0;
  HAP_compute_res_attr_init(&a);
  HAP_compute_res_attr_set_hmx_param(&a, 1);
  HAP_compute_res_attr_set_vtcm_param_v2(&a, vtcm, vtcm, vtcm);
  if (!(E_.grant = HAP_compute_res_acquire(&a, 100000))) return 2;
  HAP_compute_res_attr_get_vtcm_ptr_v2(&a, &base, &E_.size);
  E_.vtcm = base;
  return rc;
}
static void close_engine(void) {
  if (E_.grant) HAP_compute_res_release(E_.grant);
  HAP_power_destroy(E_.power);
  HAP_utils_destroy_context(E_.power);
  E_.grant = 0;
}
