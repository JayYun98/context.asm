/* Force-include only for paged/store.c and paged/storage.c in a serial
   profiling build. Production syscalls, signatures and files are unchanged. */
#include "paged/internal.h"

typedef struct { uint64_t calls, bytes, ns; } Sample;
enum { READ_PAGE, WRITE_PAGE, DATA_SYNC, META_SYNC, DISCARD, HASH, COPY, SAMPLES };
extern Sample host_samples[SAMPLES];

static inline uint64_t now_ns(void) {
    long t[2];
    if (os(__NR_clock_gettime, 1, (long)t, 0, 0, 0, 0)) __builtin_trap();
    return (uint64_t)t[0] * 1000000000 + t[1];
}

static inline void account(unsigned kind, uint64_t start, uint64_t bytes) {
    Sample *s = host_samples + kind;
    s->ns += now_ns() - start;
    s->calls++;
    s->bytes += bytes;
}

static inline long measured_os(long n, long a, long b, long c, long d, long e, long f) {
    int kind;
    switch (n) {
    case __NR_pread64: kind = READ_PAGE; break;
    case __NR_pwrite64: kind = WRITE_PAGE; break;
    case __NR_fdatasync: kind = DATA_SYNC; break;
    case __NR_fsync: kind = META_SYNC; break;
    case __NR_madvise: kind = DISCARD; break;
    default: return os(n, a, b, c, d, e, f);
    }
    uint64_t start = now_ns();
    long rc = os(n, a, b, c, d, e, f);
    account(kind, start, rc > 0 ? rc : (kind == DISCARD && !rc ? b : 0));
    return rc;
}

static inline uint64_t measured_hash(const void *src, size_t n) {
    uint64_t start = now_ns();
    uint64_t h = pc_hash(src, n);
    account(HASH, start, n);
    return h;
}

static inline void measured_copy(void *dst, const void *src, size_t n) {
    uint64_t start = now_ns();
    copy(dst, src, n);
    account(COPY, start, n);
}

#ifndef HOST_ADAPTER
#define os measured_os
#define pc_hash measured_hash
#define copy measured_copy
#endif
