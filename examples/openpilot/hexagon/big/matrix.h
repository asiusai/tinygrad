// The weight stream and the matrix engine. Only the matrix thread uses them.
#pragma once
#include "team.h"
// ***** weight stream *****
// The weights of one frame are a fixed sequence of chunks of at most 64 KB, and their bias words behind them. DMA copies them from DDR to VTCM slots while the
// engine works.
enum { SLOT = 66 << 10, SLOTS = 5, RING = 16 };  // stream_grow adds slots below the first ones
typedef struct {
  uint32_t next, control, src, dst;
} Dma;
static struct {
  const uint8_t *base;
  int count, queued, used;
  uint8_t *vtcm;
  Dma d[RING] __attribute__((aligned(128)));
  Dma *tail;
  uint8_t *place[RING];
} stream;
static const uint32_t *list;  // offset and size of every chunk
static void transfer(volatile Dma *d, const void *src, void *dst, unsigned size) {  // append to the chain
  d->next = 0;
  d->control = size | 1u << 29;  // the source is not in the caches
  d->src = (uint32_t)(uintptr_t)src;
  d->dst = (uint32_t)(uintptr_t)dst;
  __asm__ volatile("{ release(%0):st }" : : "r"(d) : "memory");
  if (!stream.tail) __asm__ volatile("dmstart(%0)" : : "r"(d) : "memory");
  else __asm__ volatile("dmlink(%0,%1)" : : "r"(stream.tail), "r"(d) : "memory");
  stream.tail = (Dma *)d;
}
static void arrive(volatile Dma *d) {
  unsigned s;
  while (!(d->control >> 31) && !LOAD(dead)) {
    __asm__ volatile("%0=dmpoll" : "=r"(s) : : "memory");
    pause();
  }
}
static void queue_chunk(uint8_t *slot) {
  if (stream.queued == stream.count) return;
  const int i = stream.queued++;
  stream.place[i % RING] = slot;
  transfer(&stream.d[i % RING], stream.base + list[2 * i], slot, list[2 * i + 1]);
}
static void stream_start(void) {
  stream.queued = stream.used = 0;
  stream.tail = 0;
  for (int i = 0; i < SLOTS; i++) queue_chunk(stream.vtcm + i * SLOT);
}
static void stream_grow(int more) {  // once per frame, when the memory is free
  for (int i = 0; i < more; i++) queue_chunk(stream.vtcm - (i + 1) * SLOT);
}
static const uint8_t *chunk(int ahead) {  // a chunk after the oldest one in use
  const int i = stream.used + ahead;
  arrive(&stream.d[i % RING]);
  return stream.place[i % RING];
}
static void stream_stop(void) {
  for (int i = 0; stream.used + i < stream.queued; i++) chunk(i);
}
static void free_chunk(void) {
  uint8_t *slot = stream.place[stream.used++ % RING];
  queue_chunk(slot);
}

// ***** engine *****
// LLVM does not assemble HMX. These words are the v68 encodings with fixed registers.
static inline __attribute__((always_inline)) void hmx_start(const void *bias) {
  register const void *r3 __asm__("r3") = bias;
  __asm__ volatile(".word 0x9203c3fe\n.word 0xa6e0c011\n" : : "r"(r3) : "memory"); /* { bias=mxmem2(r3) } { mxclracc } */
}
static inline __attribute__((always_inline)) void hmx_add(const void *act, const void *weight,
                                                          int tiles) {  // at most 64 tiles. The weight limit has half of the bytes: a larger one costs time
  register const void *r0 __asm__("r0") = act;
  register const void *r1 __asm__("r1") = weight;
  register unsigned r4 __asm__("r4") = tiles * 2048 - 1;
  register unsigned r5 __asm__("r5") = tiles * 1024 - 1;
  __asm__ volatile(".word 0x920044e0, 0x9201e5e0\n"
                   :
                   : "r"(r0), "r"(r1), "r"(r4), "r"(r5)
                   : "memory"); /* { activation.ub=mxmem(r0,r4):deep; weight.b=mxmem(r1,r5) } */
}
static inline __attribute__((always_inline)) void hmx_store(void *out) {
  register void *r2 __asm__("r2") = out;
  register unsigned r6 __asm__("r6") = 0;
  __asm__ volatile(".word 0xa6e2e60a\n" : : "r"(r2), "r"(r6) : "memory"); /* { mxmem(r2,r6):after:sat.uh=acc:2x1 } */
}
typedef struct {
  const uint8_t *in;
  int in_stride;
  uint8_t *out;
  int tile_stride, site_stride, ring;
  volatile int *busy;
  uint8_t *low;
  int low_ring;
  volatile int *low_busy;
} Place;  // strides in bytes. ring: output tiles in the buffer, or 0. low: buffer for the second pass with the low weight bytes, or 0
// Every input has in_tiles tiles of 32 channels, every output out_tiles. sites: number of 32-site tiles.
static inline void until_free(volatile int *flag) {
  while (LOAD(*flag) && !LOAD(dead)) pause();
}
static __attribute__((noinline)) void product(const Place *p, int in_tiles, int out_tiles, int sites) {
  const int even = (in_tiles + 1) & ~1, segments = (in_tiles + 63) / 64, passes = p->low ? 2 : 1, per = segments > 1 ? 1 : 64 / even / passes;
  for (int n = 0; n < out_tiles; n += per) {
    const int count = out_tiles - n < per ? out_tiles - n : per;
    const uint8_t *w[4];
    for (int s = 0; s < (sites > 1 ? segments : 1); s++) w[s] = chunk(s);
    for (int k = 0; k < count; k++) {
      const int at = p->ring ? (n + k) % p->ring : n + k;
      uint8_t *y = p->out + at * p->tile_stride;
      if (p->busy) until_free(&p->busy[at]);
      if (segments == 1) {
        for (int pass = 0; pass < passes; pass++) {
          const int i = k * passes + pass;
          const uint8_t *weight = w[0] + i * even * 1024, *bias = w[0] + count * passes * even * 1024 + i * 256;
          int stride = p->site_stride;
          if (pass) {
            const int l = (n + k) % p->low_ring;
            if (p->low_busy) until_free(&p->low_busy[l]);
            y = p->low + l * sites * 2048;
            stride = 2048;
          }
          for (int t = 0; t < sites; t++) {
            hmx_start(bias);
            hmx_add(p->in + t * p->in_stride, weight, in_tiles);
            hmx_store(y + t * stride);
          }
        }
      } else {
        const uint8_t *bias = w[0] + 65536;  // the first segment has the bias words behind its weights
        for (int t = 0; t < sites; t++) {
          hmx_start(bias);
          for (int s = 0; s < segments; s++)
            hmx_add(p->in + t * p->in_stride + s * 131072, sites > 1 || !s ? w[s] : chunk(s), s + 1 < segments ? 64 : in_tiles - 64 * s);
          hmx_store(y + t * p->site_stride);
        }
      }
      if (p->busy || p->low_busy) {
        __asm__ volatile("{ syncht }");
        if (p->busy) STORE(p->busy[at], 1);
        if (p->low_busy) STORE(p->low_busy[(n + k) % p->low_ring], 1);
        ADD(tiles_done, 1);
      }
    }
    if (!p->busy && !p->low_busy) {
      __asm__ volatile("{ syncht }");
      ADD(tiles_done, count);
    }  // one synchronization per chunk
    for (int s = 0; s < segments; s++) free_chunk();
  }
}
