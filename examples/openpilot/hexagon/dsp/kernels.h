// 16-bit integer kernels for Hexagon v68. All activations are unsigned 16-bit codes in HMX tile layout:
// a 2048-byte tile holds 32 sites x 32 channels, vector site/2, halfword channel*2 + site%2.
#pragma once
#include <stdint.h>
#include <string.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
typedef HVX_Vector V;
typedef HVX_VectorPair VV;

// LLVM does not assemble HMX. These words are the v68 encodings with fixed registers.
static inline __attribute__((always_inline)) void hmx_bias(const void *bias) {
  register const void *r0 __asm__("r0") = bias;
  __asm__ volatile(".word 0x9200c3fe  // { bias=mxmem2(r0) }\n" : : "r"(r0) : "memory");
}
// Multiply input tiles by weight tiles and store one 32-site output tile with saturation.
static inline __attribute__((always_inline)) void hmx_dot(const void *act, const void *weight, void *out, unsigned limit) {
  register const void *r0 __asm__("r0") = act; register const void *r1 __asm__("r1") = weight;
  register void *r2 __asm__("r2") = out; register unsigned r3 __asm__("r3") = limit; register unsigned r4 __asm__("r4") = limit / 2;      // the weights have half of the bytes. A larger limit costs time
  __asm__ volatile(".word 0x78004006, 0xa6e0c011\n"   /* { r6=#0; mxclracc } */
                   ".word 0x920043e0, 0x9201e4e0\n"   /* { activation.ub=mxmem(r0,r3):deep; weight.b=mxmem(r1,r4) } */
                   ".word 0xa6e2e60a\n"               /* { mxmem(r2,r6):after:sat.uh=acc:2x1 } */
                   : : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4) : "r6", "memory");
}

#define SIGN Q6_Vh_vsplat_R(0x80008000)

// Pointwise layer with 16-bit weights. weights: per output tile, the high bytes of all input tiles, then the low bytes. Both start at a 2 KB boundary.
#define EVEN(n) (((n) + 1) & ~1)
// bias: per output tile, 64 words for the high pass and 64 words for the low pass. low: LOW vectors of scratch for two tiles. All in VTCM.
// skip: an optional tensor of the output shape to add. Only the output tiles first..last-1: weights starts with those of tile first.
// A vector read of a tile that the engine has just written waits about 75 ns. So the sum of a tile waits until the engine has the next tile.
enum { LOW = 32 };
static inline __attribute__((always_inline)) void join_passes(V *y, const V *low, const V *skip, V sign) {
  if (skip) {
    for (int i = 0; i < 16; i++)
      y[i] = Q6_V_vxor_VV(Q6_Vh_vadd_VhVh_sat(Q6_V_vxor_VV(Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]), sign), Q6_V_vxor_VV(skip[i], sign)), sign);
  } else {
    for (int i = 0; i < 16; i++) y[i] = Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]);
  }
}
static __attribute__((noinline)) void pointwise_tiles(const V *act, const uint8_t *weights, const uint32_t *bias, const V *skip, V *out, V *low,
                                                      int tiles, int in_tiles, int out_tiles, int first, int last) {
  const unsigned limit = in_tiles * 2048 - 1, plane = EVEN(in_tiles) * 1024;
  const V sign = SIGN;
  V *before = 0, *before_low = 0;
  const V *before_skip = 0;
  for (int n = first, count = 0; n < last; n++) {
    const uint8_t *w = weights + (n - first) * plane * 2;
    for (int t = 0; t < tiles; t++, count++) {
      const V *a = act + t * in_tiles * 16;
      V *y = out + (t * out_tiles + n) * 16, *l = low + (count & 1) * 16;
      hmx_bias(bias + n * 128);
      hmx_dot(a, w, y, limit);
      hmx_bias(bias + n * 128 + 64);
      hmx_dot(a, w + plane, l, limit);
      if (before) join_passes(before, before_low, before_skip, sign);
      before = y; before_low = l; before_skip = skip ? skip + (t * out_tiles + n) * 16 : 0;
    }
  }
  if (before) join_passes(before, before_low, before_skip, sign);
}

static void pointwise(const V *act, const uint8_t *weights, const uint32_t *bias, const V *skip, V *out, V *low, int tiles, int in_tiles, int out_tiles) {
  pointwise_tiles(act, weights, bias, skip, out, low, tiles, in_tiles, out_tiles, 0, out_tiles);
}

// gelu(x) = max(x, 0) - h(|x|). Input code 32768 is zero. The output step is half of the input step of the channel.
// The table holds h(u) for u in 0..6 in 64 quadratic segments. Vectors per 32 channels, each channel twice:
typedef struct { V limit, shift, gain, size, zero; } GeluChannels;
static inline VV lut64(V index, V table) {
  VV r = Q6_Wh_vlut16_VbVhR(index, table, 0);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 1);
  r = Q6_Wh_vlut16or_WhVbVhR(r, index, table, 2);
  return Q6_Wh_vlut16or_WhVbVhR(r, index, table, 3);
}
static __attribute__((noinline)) void gelu(const V *src, V *dst, const V table[3], const GeluChannels *channels, int tiles, int channel_tiles, int first, int last) {
  const V sign = SIGN, low = Q6_Vh_vsplat_R(511), none = Q6_V_vzero(), c0 = table[0], c1 = table[1], c2 = table[2];
  for (int c = first; c < last; c++) {
    const V limit = channels[c].limit, shift = channels[c].shift, gain = channels[c].gain, size = channels[c].size, zero = channels[c].zero;
    for (int t = 0; t < tiles; t++) {
      const V *s = src + (t * channel_tiles + c) * 16;
      V *d = dst + (t * channel_tiles + c) * 16;
      for (int i = 0; i < 16; i += 2) {
        V a = Q6_V_vxor_VV(s[i], sign), b = Q6_V_vxor_VV(s[i + 1], sign);
        V ua = Q6_Vh_vasl_VhVh(Q6_Vh_vmin_VhVh(Q6_Vh_vabs_Vh_sat(a), limit), shift);
        ua = Q6_Vh_vadd_VhVh(ua, Q6_Vh_vmpy_VhVh_s1_rnd_sat(ua, gain));
        V ub = Q6_Vh_vasl_VhVh(Q6_Vh_vmin_VhVh(Q6_Vh_vabs_Vh_sat(b), limit), shift);
        ub = Q6_Vh_vadd_VhVh(ub, Q6_Vh_vmpy_VhVh_s1_rnd_sat(ub, gain));
        V index = Q6_Vb_vshuffe_VbVb(Q6_Vuh_vlsr_VuhR(ub, 9), Q6_Vuh_vlsr_VuhR(ua, 9));
        V fa = Q6_Vh_vasl_VhR(Q6_V_vand_VV(ua, low), 6), fb = Q6_Vh_vasl_VhR(Q6_V_vand_VV(ub, low), 6);
        VV k0 = lut64(index, c0), k1 = lut64(index, c1), k2 = lut64(index, c2);
        V ha = Q6_Vh_vadd_VhVh(Q6_V_lo_W(k1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_lo_W(k2), fa));
        V hb = Q6_Vh_vadd_VhVh(Q6_V_hi_W(k1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(Q6_V_hi_W(k2), fb));
        ha = Q6_Vh_vadd_VhVh(Q6_V_lo_W(k0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(ha, fa));
        hb = Q6_Vh_vadd_VhVh(Q6_V_hi_W(k0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(hb, fb));
        V pa = Q6_Vh_vasl_VhR(Q6_Vh_vmax_VhVh(a, none), 1), pb = Q6_Vh_vasl_VhR(Q6_Vh_vmax_VhVh(b, none), 1);
        d[i] = Q6_Vuh_vadd_VuhVuh_sat(pa, Q6_Vh_vsub_VhVh(zero, Q6_Vh_vmpy_VhVh_s1_rnd_sat(ha, size)));
        d[i + 1] = Q6_Vuh_vadd_VuhVuh_sat(pb, Q6_Vh_vsub_VhVh(zero, Q6_Vh_vmpy_VhVh_s1_rnd_sat(hb, size)));
      }
    }
  }
}

// Depthwise filters (model.c): per 32 channels, bias and shift words, and the code (minus 32768) of a zero input for the padding.
// weights: per 32 channels and kernel row, the halfword pairs for the even output site, then for the odd site.
typedef struct { V bias, shift, pad; } DepthwiseChannels;
