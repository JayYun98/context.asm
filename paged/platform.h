#ifndef CC_PAGED_PLATFORM_H
#define CC_PAGED_PLATFORM_H

#include <asm/unistd.h>
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/mman.h>

static inline long os(long number, long a, long b, long c, long d, long e, long f) {
    register long r10 __asm__("r10") = d;
    register long r8 __asm__("r8") = e;
    register long r9 __asm__("r9") = f;
    __asm__ volatile ("syscall" : "+a"(number)
                      : "D"(a), "S"(b), "d"(c), "r"(r10), "r"(r8), "r"(r9)
                      : "rcx", "r11", "memory", "cc");
    return number;
}

static inline void *reserve_mapping(size_t n, int flags) {
    long p = os(__NR_mmap, 0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | flags, -1, 0);
    return p < 0 ? NULL : (void *)p;
}

static inline void *reserve(size_t n) {
    return reserve_mapping(n, 0);
}

static inline void release(void *p, size_t n) {
    if (p) os(__NR_munmap, (long)p, n, 0, 0, 0, 0);
}

static inline void copy(void *dst, const void *src, size_t n) {
    __asm__ volatile ("rep movsb" : "+D"(dst), "+S"(src), "+c"(n) : : "memory");
}

static inline int equal(const void *a, const void *b, size_t n) {
    unsigned char same;
    if (n >= 64) {
        size_t words = n / 8;
        __asm__ volatile ("repe cmpsq; sete %0" : "=q"(same), "+D"(a), "+S"(b), "+c"(words)
                          : : "memory", "cc");
        if (!same) return 0;
        n %= 8;
    }
    if (!n) return 1;
    __asm__ volatile ("repe cmpsb; sete %0" : "=q"(same), "+D"(a), "+S"(b), "+c"(n) : : "memory", "cc");
    return same;
}

#endif
