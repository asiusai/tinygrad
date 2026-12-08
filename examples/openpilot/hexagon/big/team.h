// One matrix thread and two vector threads. The matrix thread posts groups of tasks. Both vector threads take the tasks in order.
#pragma once
#include "common.h"
enum { WORKERS = 2, GROUPS = 32 };  // QCS6490 has two vector contexts
#define LOAD(x) __atomic_load_n(&(x), __ATOMIC_ACQUIRE)
// Before a signal, wait until the writes of this thread are complete (syncht). The compiler's release (:at) waits for the memory traffic of all threads:
// it made the vector threads 1.75 times slower. A release with :st is only correct for the same thread and its DMA.
static inline void store_release(volatile int *p, int v) {
  __asm__ volatile("{ syncht }" : : : "memory");
  *p = v;
}
static inline int add_release(volatile int *p, int v) {
  __asm__ volatile("{ syncht }" : : : "memory");
  return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
#define STORE(x, v) store_release((volatile int *)&(x), v)
#define ADD(x, v) add_release((volatile int *)&(x), v)
// A wait that takes longer than half a second ends all waits. The call then returns an error.
static int dead;
static Handle started;
static inline void pause(void) {
  static unsigned turns;
  __asm__ volatile("{ pause(#8) }");
  if (!(++turns & 1023) && HAP_perf_get_time_us() - started > 500000) __atomic_store_n(&dead, 1, __ATOMIC_RELAXED);
}
typedef struct {
  V *x, *z, *h, *b;
  const void *p, *q;
  int sites, tiles, hidden, height, width, n, band, per;
} Job;
typedef void (*Work)(const Job *, int worker, int index);
// Two queues. URGENT: tasks that wait for output tiles of the matrix engine. LATER: all others. A free worker looks at them in this order.
enum { URGENT, LATER, QUEUES };
typedef struct {
  Work fn;
  Job job;
  int count, gate, first, step, after, taken, done;
} Group;  // gate: task i waits for matrix tile first + i * step. after: this group must be complete
typedef struct {
  Group g[GROUPS];
  int posted, current;
} Queue;
static struct {
  Queue q[QUEUES];
  int lock, stop;
  Thread thread[WORKERS];
} team;
static int tiles_done;  // output tiles that the matrix engine has finished
static V *scratch[WORKERS];
static int complete(int id) {  // id: number in its queue * 4 + queue
  if (id < 0 || LOAD(dead)) return 1;
  Queue *q = &team.q[id & 3];
  const int n = id >> 2;
  if (n <= LOAD(q->posted) - GROUPS - 1) return 1;
  Group *g = &q->g[n % GROUPS];
  return LOAD(g->done) >= g->count;
}
static Group *next_task(int *index) {
  Group *found = 0;
  while (__atomic_exchange_n(&team.lock, 1, __ATOMIC_ACQUIRE) && !LOAD(dead)) pause();
  for (int k = 0; k < QUEUES && !found; k++) {
    Queue *q = &team.q[k];
    while (q->current < LOAD(q->posted)) {
      Group *g = &q->g[q->current % GROUPS];
      if (g->taken == g->count) {
        q->current++;
        continue;
      }
      if ((!g->gate || LOAD(tiles_done) - (g->first + g->taken * g->step) >= 0) && complete(g->after)) {
        *index = g->taken++;
        found = g;
      }
      break;
    }
  }
  __asm__ volatile("{ syncht }" : : : "memory");
  __atomic_exchange_n(&team.lock, 0, __ATOMIC_RELAXED);  // a plain store can get lost between the locked load and store of another thread
  return found;
}
static void *worker_main(void *arg) {
  const int me = (int)(uintptr_t)arg;
  qurt_hvx_lock(1);
  for (;;) {
    int i;
    Group *g = next_task(&i);
    if (!g) {
      if (LOAD(team.stop) || LOAD(dead)) break;
      pause();
      continue;
    }
    g->fn(&g->job, me, i);
    ADD(g->done, 1);
  }
  qurt_hvx_unlock();
  return 0;
}
// Returns the id of the group.
static int post(Work fn, const Job *job, int count, int gate, int first, int step, int after) {
  const int queue = gate ? URGENT : LATER;
  Queue *q = &team.q[queue];
  const int n = q->posted;
  Group *g = &q->g[n % GROUPS];
  if (n >= GROUPS)
    while ((LOAD(g->done) < g->count || LOAD(q->current) <= n - GROUPS) && !LOAD(dead)) pause();
  g->fn = fn;
  g->job = *job;
  g->count = count;
  g->gate = gate;
  g->first = first;
  g->step = step;
  g->after = after;
  g->taken = g->done = 0;
  STORE(q->posted, n + 1);
  return n * 4 + queue;
}
static void finish(int id) {
  while (!complete(id)) pause();
}
// Threads of the DSP system, with priority on the internal bus
typedef struct {
  char name[16];
  uint8_t partition, stid;
  uint16_t priority;
  uint8_t group, bus;
  uint16_t test;
  unsigned stack_size;
  void *stack;
  uint16_t detach;
} Attributes;
extern int qurt_thread_create(Thread *, Attributes *, void (*)(void *), void *), qurt_thread_join(Thread, int *), qurt_thread_get_priority(Thread);
extern Thread qurt_thread_get_id(void);
extern void qurt_thread_exit(int);
static uint8_t stacks[WORKERS][32768] __attribute__((aligned(128)));
static void worker_entry(void *arg) {
  worker_main(arg);
  qurt_thread_exit(0);
}
static void team_start(void) {
  memset(&team, 0, sizeof(team));
  tiles_done = 0;
  for (int i = 0; i < WORKERS; i++) {
    Attributes a;
    memset(&a, 0, sizeof(a));
    a.name[0] = 'v';
    a.name[1] = '0' + i;
    a.priority = qurt_thread_get_priority(qurt_thread_get_id());
    a.bus = 1;
    a.test = 0xfffe;
    a.stack_size = sizeof(stacks[i]);
    a.stack = stacks[i];
    qurt_thread_create(&team.thread[i], &a, worker_entry, (void *)(uintptr_t)i);
  }
}
static void team_stop(void) {
  STORE(team.stop, 1);
  for (int i = 0; i < WORKERS; i++) {
    int status;
    qurt_thread_join(team.thread[i], &status);
  }
}
