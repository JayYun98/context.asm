#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define HOST_ADAPTER
#include "benchmarks/qwen4/host_profile.h"

Sample host_samples[SAMPLES];
static int fail_read;

long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f) {
    if (fail_read && number == __NR_pread64) return -EIO;
    return os(number, a, b, c, d, e, f);
}

enum { P = 65536, HEADER = 24 };
static const uint32_t ids[] = {1, 2};
static const cc_span parent = {ids, 1}, child = {ids, 2};

static void expect(cc_cache *c, cc_span key, const void *want, size_t n) {
    const void *payload;
    cc_result hit = cc_borrow_exact(c, key.ids, key.count, &payload);
    assert(hit.tokens == key.count && hit.bytes == n && !memcmp(payload, want, n));
}

static void exercise(uint64_t ram) {
    char path[] = "build/page-fill-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_RDONLY | O_DIRECTORY);
    cc_options opts = {2, 4 * P, P, ram, 6 * P, CC_IO_WORKER};
    cc_cache *c = cc_create_paged(&opts, (uint8_t[32]){1});
    assert(dir >= 0 && c && cc_bind(c, dir, 2));
    uint8_t base[2 * P], want[2 * P + HEADER];
    memset(base, 'a', P);
    memset(base + P, 'b', P);
    assert(cc_put(c, ids, 1, base, sizeof base));
    memset(want, 'a', HEADER);
    memcpy(want + HEADER, base, sizeof base);
    cc_region regions[] = {
        {CC_REGION_REPLACE, 0, HEADER, want, 2 * HEADER},
        {CC_REGION_APPEND, HEADER, sizeof base - HEADER, NULL, 0},
    };
    cc_metrics m;
    if (!ram) {
        fail_read = 1;
        for (int i = 0; i < 20; ++i)
            assert(cc_capture_regions(c, parent, child, regions, 2) == -EIO);
        fail_read = 0;
        assert(!cc_key_size(c, child));
        assert(!cc_metrics_read(c, &m) && !m.ram_bytes && m.unique_pages == 2);
    }
    host_samples[COPY] = (Sample){0};
    assert(!cc_capture_regions(c, parent, child, regions, 2) && !cc_status(c));
    assert(host_samples[COPY].calls && host_samples[COPY].bytes <= sizeof want + 128);
    assert(!cc_metrics_read(c, &m) && m.ram_bytes <= ram);
    assert(m.unique_pages == 4 && m.shared_pages == 1 && m.written_bytes == 3 * P + HEADER);
    expect(c, child, want, sizeof want);
    expect(c, parent, base, sizeof base);
    assert(!cc_destroy(c));

    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.generation == 2);
    expect(c, child, want, sizeof want);
    expect(c, parent, base, sizeof base);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(path));
}

/* B is the oldest resident. Restoring A+B must evict C, not B then C. */
static void retain_shared(void) {
    char path[] = "build/retain-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_RDONLY | O_DIRECTORY);
    cc_options opts = {2, 4 * P, P, 2 * P, 6 * P, CC_IO_WORKER};
    cc_cache *c = cc_create_paged(&opts, (uint8_t[32]){1});
    assert(dir >= 0 && c && cc_bind(c, dir, 2));
    uint8_t data[3 * P];
    memset(data, 'a', P);
    memset(data + P, 'b', P);
    memset(data + 2 * P, 'c', P);
    assert(cc_put(c, ids, 1, data, 2 * P));
    assert(cc_put(c, ids + 1, 1, data + 2 * P, P));
    host_samples[COPY] = host_samples[DISCARD] = (Sample){0};
    expect(c, parent, data, 2 * P);
    assert(cc_tier(c) == CC_MIXED);
    assert(host_samples[DISCARD].bytes == P);
    assert(host_samples[COPY].bytes <= 2 * P + 128);
    expect(c, parent, data, 2 * P);
    assert(cc_tier(c) == CC_RAM);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(path));
}

int main(void) {
    retain_shared();
    exercise(0);
    exercise(2 * P);
    puts("page fill: single copy, sharing, interrupted fill and reopen OK");
}
