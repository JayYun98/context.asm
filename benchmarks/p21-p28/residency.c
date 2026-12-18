// Measure demand-load working storage in a fresh process. The output
// buffer is required even when the retained page budget is zero.
#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

enum { P = 65536, N = 512 * P };
static const uint8_t domain[32] = {5, 42};
static const uint32_t ids[] = {1234};

static long micros(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

static struct rusage usage(void) {
    struct rusage stats;
    assert(!getrusage(RUSAGE_SELF, &stats));
    return stats;
}

static uint64_t fill(void *unused, void *dst, uint64_t len) {
    (void)unused;
    for (int i = 0; i < N / P; ++i) {
        char *page = (char *)dst + i * P;
        memset(page, i & 255, P);
        memcpy(page, &i, sizeof(i));
    }
    return len;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    cc_options o = {1, N + P, P, 0, N, CC_IO_AUTO};
    int dir = open(argv[1], O_DIRECTORY | O_RDONLY);
    assert(dir >= 0);
    if (!strcmp(argv[2], "prepare")) {
        cc_cache *c = cc_create_paged(&o, domain);
        assert(c && cc_bind(c, dir, 1));
        assert(cc_capture(c, ids, 1, NULL, N, fill) && !cc_status(c));
        assert(!cc_destroy(c));
    } else {
        o.ram_bytes = strtoul(argv[2], NULL, 10) * P;
        cc_cache *c = cc_create_paged(&o, domain);
        assert(c && cc_bind(c, dir, 1));
        struct rusage before = usage();
        long begin = micros();
        const void *p = NULL;
        cc_result result = cc_borrow(c, ids, 1, &p);
        long first = micros() - begin;
        assert(result.bytes == N && result.tokens == 1 && cc_tier(c) == CC_FILE);
        struct rusage after = usage();
        for (int i = 0; i < N / P; ++i) {
            const char *data = (const char *)p + i * P;
            assert(!memcmp(data, &i, sizeof(i)) && (uint8_t)data[P - 1] == (i & 255));
        }
        cc_metrics m;
        assert(!cc_metrics_read(c, &m) && m.ram_bytes == o.ram_bytes);
        printf("payload=%d keep=%" PRIu64 " first_us=%ld maxrss_KiB=%ld->%ld minflt=%ld read=%" PRIu64 "\n",
               N, o.ram_bytes, first, before.ru_maxrss, after.ru_maxrss,
               after.ru_minflt - before.ru_minflt, m.read_bytes);
        if (o.ram_bytes == N) {
            begin = micros();
            for (int i = 0; i < 64; ++i) {
                cc_result hit = cc_borrow_exact(c, ids, 1, &p);
                assert(hit.bytes == N && hit.tokens == 1 && cc_tier(c) == CC_RAM);
                int page = (i * 53) % (N / P);
                assert(!memcmp((const char *)p + page * P, &page, sizeof(page)));
            }
            printf("64 resident borrows, one word checked per borrow: %ld us\n", micros() - begin);
        }
        assert(!cc_destroy(c));
    }
    assert(!close(dir));
}
