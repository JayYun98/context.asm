#include "paged.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>

#define PAGE 4096
static const uint8_t domain[CC_DOMAIN_BYTES] = {0x4a, 0x9c};
static const uint32_t key[] = {1, 2, 3, 4};
static const uint32_t other[] = {10, 20};
static const cc_options options = {3, 16 * PAGE, PAGE, 5 * PAGE, 0, CC_IO_AUTO};

static cc_metrics stats(cc_cache *cache) {
    cc_metrics m;
    assert(!cc_metrics_read(cache, &m));
    return m;
}

static void verify(cc_cache *cache, const uint32_t *ids, int n, int match,
                   const void *expected, size_t size) {
    const void *ptr = NULL;
    cc_result r = cc_borrow(cache, ids, n, &ptr);
    assert(r.tokens == (uint64_t)match && r.bytes == size);
    if (size) assert(ptr && !memcmp(ptr, expected, size));
    else assert(!ptr);
}

static void direct_match(void) {
    uint8_t data[2 * PAGE + 17], want[sizeof data], dst[sizeof data + 1];
    cc_cache *c = cc_create_paged(&options, domain);
    assert(c);
    for (size_t i = 0; i < sizeof data; ++i) data[i] = i % 251;
    memcpy(want, data, sizeof data);
    assert(cc_put(c, key, 2, data, sizeof data));
    memset(data, 0, sizeof data); /* put must have consumed the caller buffer */
    memset(dst, 0xa5, sizeof dst);
    cc_result r = cc_match(c, key, 4, dst, sizeof data - 1);
    assert(!r.tokens && !r.bytes && cc_tier(c) == CC_MISS);
    for (size_t i = 0; i < sizeof dst; ++i) assert(dst[i] == 0xa5);
    r = cc_match(c, key, 4, dst, sizeof data);
    assert(r.tokens == 2 && r.bytes == sizeof data && cc_tier(c) == CC_RAM);
    assert(!memcmp(dst, want, sizeof data) && dst[sizeof data] == 0xa5);
    assert(!cc_match(c, other, 2, dst, sizeof dst).tokens && cc_tier(c) == CC_MISS);
    assert(!cc_destroy(c));
}

static void sharing(void) {
    uint8_t payload[3 * PAGE + 17], copy[sizeof payload + 200];
    memset(payload, 12, sizeof payload);
    memset(payload + PAGE, 53, PAGE);
    cc_cache *cache = cc_create_paged(&options, domain);
    assert(cache);
    assert(cc_put(cache, key, 2, payload, sizeof payload));
    assert(cc_put(cache, other, 2, payload, sizeof payload));
    cc_metrics m = stats(cache);
    assert(m.logical_bytes == 2 * sizeof payload && m.checkpoints == 2);
    assert(m.references == 8 && m.unique_pages == 3 && m.ram_bytes == 3 * PAGE);
    verify(cache, key, 4, 2, payload, sizeof payload);
    assert(cc_tier(cache) == CC_RAM);
    const void *exact = payload;
    assert(!cc_borrow_exact(cache, key, 4, &exact).tokens && !exact);
    assert(cc_borrow_exact(cache, key, 2, &exact).tokens == 2);
    assert(!memcmp(exact, payload, sizeof payload));
    payload[PAGE + 19] ^= 1;
    assert(cc_put(cache, key, 3, payload, sizeof payload));
    assert(stats(cache).unique_pages == 4);
    verify(cache, key, 4, 3, payload, sizeof payload);
    cc_result raw = cc_export(cache, key, 4, copy, sizeof copy);
    assert(raw.tokens == 3 && raw.bytes == CC_HEADER_BYTES + 12 + sizeof payload);
    assert(!memcmp(copy, "CTXASM01", 8));
    cc_cache *legacy = cc_create(1, sizeof copy, domain);
    assert(legacy && cc_import(legacy, copy, raw.bytes));
    verify(legacy, key, 4, 3, payload, sizeof payload);
    assert(!cc_destroy(legacy));
    payload[PAGE + 19] ^= 1;
    verify(cache, key, 2, 2, payload, sizeof payload);
    verify(cache, other, 2, 2, payload, sizeof payload);
    assert(!cc_destroy(cache));
}

static void pressure(void) {
    cc_options small = options;
    small.ram_bytes = 2 * PAGE;
    cc_cache *c = cc_create_paged(&small, domain);
    assert(c);
    uint8_t data[3 * PAGE] = {0};
    data[PAGE] = 1;
    data[2 * PAGE] = 2;
    assert(cc_put(c, key, 1, data, PAGE));
    assert(cc_put(c, other, 1, data + PAGE, PAGE));
    assert(!cc_put(c, key, 1, data, sizeof data));
    verify(c, other, 2, 1, data + PAGE, PAGE);
    verify(c, key, 4, 1, data, PAGE);
    assert(stats(c).evictions == 0 && stats(c).unique_pages == 2);
    assert(cc_put(c, key, 2, data + 2 * PAGE, PAGE));
    assert(stats(c).evictions == 1);
    verify(c, other, 1, 0, NULL, 0);
    verify(c, key, 4, 2, data + 2 * PAGE, PAGE);
    assert(!cc_destroy(c));
}

static void branching(void) {
    cc_options o = options;
    o.ram_bytes = 9 * PAGE;
    cc_cache *c = cc_create_paged(&o, domain);
    uint8_t before[5 * PAGE] = {0}, after[sizeof before + 8] = {0};
    for (unsigned i = 0; i < 5; ++i) before[i * PAGE] = i + 1;
    memcpy(after, before, sizeof before);
    cc_span parent = {key, 2}, child = {key, 3};
    const cc_edit changes[] = {{PAGE-1, 3, "a\0c"}, {PAGE+9, 2, "de"}, {4*PAGE+12, 1, "f"}};
    for (size_t i = 0; i < 3; ++i)
        memcpy(after + changes[i].offset, changes[i].data, changes[i].bytes);
    assert(c && cc_put(c, key, 2, before, sizeof before));
    assert(cc_fork(c, child, parent, sizeof before, NULL, 0) == -ENOENT);
    assert(!cc_fork(c, parent, child, sizeof after, changes, 3));
    assert(stats(c).references == 11 && stats(c).unique_pages == 9);
    verify(c, key, 4, 3, after, sizeof after);
    verify(c, key, 2, 2, before, sizeof before);
    cc_edit bad[] = {{10, 3, "abc"}, {12, 3, "def"}};
    assert(cc_fork(c, child, child, 14, bad, 2) == -EINVAL);
    bad[1].offset = UINT64_MAX;
    assert(cc_fork(c, child, child, 15, bad, 2) == -EINVAL);
    verify(c, key, 4, 3, after, sizeof after);
    assert(!cc_fork(c, child, child, PAGE + 1, NULL, 0));
    verify(c, key, 4, 3, after, PAGE + 1);
    verify(c, key, 2, 2, before, sizeof before);
    assert(stats(c).forks == 2 && stats(c).unique_pages == 7);
    assert(!cc_destroy(c));
}

int main(void) {
    direct_match();
    sharing();
    pressure();
    branching();
    puts("paged: sharing, pressure, COW fork and v1 export OK");
}
