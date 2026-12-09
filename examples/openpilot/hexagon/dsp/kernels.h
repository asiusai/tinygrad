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
// bias: per output tile, 64 words for the high pass and 64 words for the low pass. low: one tile of scratch. All in VTCM.
// skip: an optional tensor of the output shape to add. Only the output tiles first..last-1: weights starts with those of tile first.
static __attribute__((noinline)) void pointwise_tiles(const V *act, const uint8_t *weights, const uint32_t *bias, const V *skip, V *out, V *low,
                                                      int tiles, int in_tiles, int out_tiles, int first, int last) {
  const unsigned limit = in_tiles * 2048 - 1, plane = EVEN(in_tiles) * 1024;
  const V sign = SIGN;
  for (int n = first; n < last; n++) {
    const uint8_t *w = weights + (n - first) * plane * 2;
    for (int t = 0; t < tiles; t++) {
      const V *a = act + t * in_tiles * 16;
      V *y = out + (t * out_tiles + n) * 16;
      hmx_bias(bias + n * 128);
      hmx_dot(a, w, y, limit);
      hmx_bias(bias + n * 128 + 64);
      hmx_dot(a, w + plane, low, limit);
      if (skip) {
        const V *s = skip + (t * out_tiles + n) * 16;
        for (int i = 0; i < 16; i++)
          y[i] = Q6_V_vxor_VV(Q6_Vh_vadd_VhVh_sat(Q6_V_vxor_VV(Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]), sign), Q6_V_vxor_VV(s[i], sign)), sign);
      } else {
        for (int i = 0; i < 16; i++) y[i] = Q6_Vuh_vadd_VuhVuh_sat(y[i], low[i]);
      }
    }
  }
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

// Depthwise filter, stride 1. Per 32 channels: bias and shift words, and the code (minus 32768) of a zero input for the padding.
// weights: per 32 channels and kernel row, the halfword pairs for the even output site, then for the odd site.
// line: 3/2 width + 2 vectors of scratch. Rows row0..row1-1 are computed, so two threads can share a layer.
typedef struct { V bias, shift, pad; } DepthwiseChannels;
static inline __attribute__((always_inline)) void depthwise(const V *src, V *dst, const V *weights, const DepthwiseChannels *channels, V *line,
                                                            int height, int width, int channel_tiles, int times, int taps, int row0, int row1) {
  const int outputs = channel_tiles * times, half = taps / 2, pairs = (taps + 1) / 2, columns = width / 2;
  const V sign = SIGN;
  V *padding = line + width;                // line has room for width + width/2 + 2 vectors
  for (int o = 0; o < outputs; o++) {
    const int c = o / times;                  // output tile c*times+m holds the outputs m of the input channels of tile c
    const V bias = channels[o].bias, shift = channels[o].shift, pad = channels[o].pad;
    for (int x = 0; x < columns + 2; x++) padding[x] = Q6_V_vxor_VV(pad, sign);
    for (int y = row0; y < row1; y++) {
      for (int x = 0; x < width; x++) line[x] = bias;
      for (int r = 0; r < taps; r++) {
        const int iy = y + r - half, first = iy * columns;
        const int outside = iy < 0 || iy >= height;
        const V *w = weights + (o * taps + r) * pairs * 2;
#define AT(x) Q6_V_vxor_VV(outside ? padding[x] : src[((first + (x)) / 16 * channel_tiles + c) * 16 + (first + (x)) % 16], sign)
        if (taps == 7) {
          const V w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], o0 = w[4], o1 = w[5], o2 = w[6], o3 = w[7];
          V a = pad, b = pad, d = AT(0), e = AT(1);
          for (int x = 0; x < columns; x++) {
            V f = x + 2 < columns ? AT(x + 2) : pad;
            V even = line[2 * x], odd = line[2 * x + 1];
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, a, w0); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, b, o0);
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, b, w1); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, d, o1);
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, d, w2); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, e, o2);
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, e, w3); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, f, o3);
            line[2 * x] = even; line[2 * x + 1] = odd;
            a = b; b = d; d = e; e = f;
          }
        } else if (taps == 5) {
          const V w0 = w[0], w1 = w[1], w2 = w[2], o0 = w[3], o1 = w[4], o2 = w[5];
          V b = pad, d = AT(0);
          for (int x = 0; x < columns; x++) {
            V e = x + 1 < columns ? AT(x + 1) : pad;
            V even = line[2 * x], odd = line[2 * x + 1];
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, b, w0); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, b, o0);
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, d, w1); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, d, o1);
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, e, w2); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, e, o2);
            line[2 * x] = even; line[2 * x + 1] = odd;
            b = d; d = e;
          }
        } else {
          const V w0 = w[0], w1 = w[1], o0 = w[2], o1 = w[3];
          V b = pad, d = AT(0);
          for (int x = 0; x < columns; x++) {
            V e = x + 1 < columns ? AT(x + 1) : pad;
            V even = line[2 * x], odd = line[2 * x + 1];
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, b, w0); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, d, o0);
            even = Q6_Vw_vdmpyacc_VwVhVh_sat(even, d, w1); odd = Q6_Vw_vdmpyacc_VwVhVh_sat(odd, e, o1);
            line[2 * x] = even; line[2 * x + 1] = odd;
            b = d; d = e;
          }
        }
#undef AT
      }
      for (int x = 0, at = y * columns; x < columns; x++, at++)
        dst[(at / 16 * outputs + o) * 16 + at % 16] =
          Q6_V_vxor_VV(Q6_Vh_vsat_VwVw(Q6_Vw_vasr_VwVw(line[2 * x + 1], shift), Q6_Vw_vasr_VwVw(line[2 * x], shift)), sign);
    }
  }
}
static __attribute__((noinline)) void depthwise7(const V *s, V *d, const V *w, const DepthwiseChannels *c, V *l, int h, int wd, int n, int r0, int r1) { depthwise(s, d, w, c, l, h, wd, n, 1, 7, r0, r1); }
static __attribute__((noinline)) void depthwise3(const V *s, V *d, const V *w, const DepthwiseChannels *c, V *l, int h, int wd, int n, int times, int r0, int r1) { depthwise(s, d, w, c, l, h, wd, n, times, 3, r0, r1); }
