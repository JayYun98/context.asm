/* Diagnostic builds only: preinclude for store.c and storage.c. */
#include "paged/internal.h"

typedef struct { uint64_t count, bytes, ns; } sample;
#ifdef HICACHE_DEFINE_TRACE
PUBLIC sample hicache_trace[520];
#else
extern PUBLIC sample hicache_trace[520];
#endif

static inline uint64_t bench_time(void) {
    long now[2];
    os(__NR_clock_gettime, 1, (long)now, 0, 0, 0, 0);
    return now[0] * 1000000000ull + now[1];
}

static inline void mark(unsigned op, uint64_t bytes, uint64_t t) {
    uint64_t elapsed = bench_time() - t;
    sample *r = hicache_trace + op;
    ++r->count;
    r->bytes += bytes;
    r->ns += elapsed;
}

static inline long trace_sys(long nr, long a, long b, long c, long d, long e, long f) {
    uint64_t t = bench_time();
    long rc = os(nr, a, b, c, d, e, f);
    if (nr >= 0 && nr < 512)
        mark(nr, nr == __NR_pread64 || nr == __NR_pwrite64 ? c : 0, t);
    return rc;
}

static inline uint64_t trace_hash(const void *data, size_t n) {
    uint64_t t = bench_time();
    uint64_t h = pc_hash(data, n);
    mark(512, n, t);
    return h;
}

static inline void trace_copy(void *dst, const void *src, size_t n) {
    if (n < 4096) return copy(dst, src, n);
    uint64_t t = bench_time();
    copy(dst, src, n);
    mark(513, n, t);
}

static inline int trace_equal(const void *a, const void *b, size_t n) {
    if (n < 4096) return equal(a, b, n);
    uint64_t t = bench_time();
    int same = equal(a, b, n);
    mark(514, n, t);
    return same;
}

static inline void *trace_reserve(size_t n) {
    uint64_t t = bench_time();
    void *p = reserve(n);
    mark(9, n, t);
    return p;
}

static inline void trace_release(void *p, size_t n) {
    if (!p) return;
    uint64_t t = bench_time();
    release(p, n);
    mark(11, n, t);
}

#define os trace_sys
#define pc_hash trace_hash
#define copy trace_copy
#define equal trace_equal
#define reserve trace_reserve
#define release trace_release
