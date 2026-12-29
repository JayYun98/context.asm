/* Run the controller boundary without Linux or a GPU. */
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../llm-asm/q4_regions.c"

static const Q4Region plan[] = {
    {1, 2, 0}, {2, 3, 0}, {3, 0, 2}, {4, 0, 2}, {5, 4, 0}
};
static const uint8_t base[] = {
    [0] = 2, [8] = 1, [12] = 2, [16] = 42,
    [24] = 1, 2, 3, 4, 5, 'a','a','b','b', 'A','A','B','B', 6,7,8,9
};
static uint8_t child[] = {
    [0] = 3, [8] = 2, [12] = 3, [16] = 42,
    [24] = 9, 8, 7, 6, 5, 'a','a','b','b','c','c', 'A','A','B','B','C','C', 4,3,2,1
};
static const Q4Region indexed[] = {
    {1, 2, 0}, {2, 3, 0}, {3, 0, 2}, {4, 0, 2}, {5, 4, 0},
    {6, 0, 256}, {7, 0, 64}
};
enum { FIXED = 24 + 2 + 3 + 4, STRIDE = 2 + 2 + 256 + 64 };
static uint8_t prefix[FIXED + 4 * STRIDE], extended[FIXED + 8 * STRIDE];
static uint32_t ids[] = {1, 2, 3, 4, 5, 6, 7, 8};
static int puts_seen, forks_seen;
static int reject;

cc_result cc_borrow(cc_cache *cache, const uint32_t *key, uint64_t count, const void **out) {
    assert(!cache && key == ids);
    if (count == 8) {
        *out = prefix;
        return (cc_result){4, sizeof(prefix)};
    }
    assert(count == 3);
    *out = base;
    return (cc_result){2, sizeof(base)};
}

cc_result cc_borrow_exact(cc_cache *cache, const uint32_t *key, uint64_t count,
                          const void **out) {
    cc_result hit = cc_borrow(cache, key, count, out);
    return hit.tokens == count ? hit : (cc_result){0, 0};
}

uint64_t cc_put(cc_cache *cache, const uint32_t *key, uint64_t count,
                const void *payload, uint64_t bytes) {
    assert(!cache && key == ids);
    if (count == 3) assert(payload == child && bytes == sizeof(child));
    else assert((count == 8 || count == 7) && payload == extended && bytes == FIXED + count * STRIDE);
    ++puts_seen;
    return 1;
}

int64_t cc_capture_regions(cc_cache *cache, cc_span from, cc_span to,
                           const cc_region *r, uint64_t count) {
    assert(!cache && to.ids == ids && !memcmp(from.ids, ids, 4 * from.count));
    int qsa = to.count == 8;
    assert(qsa ? from.count == 4 && count == 8 : from.count == 2 && to.count == 3 && count == 6);
    const uint8_t *snapshot = qsa ? extended : child;
    size_t p = 0, c = 0;
    for (size_t i = 0; i < count; ++i) {
        assert(r[i].parent_offset == p);
        p += r[i].parent_bytes;
        if (i == 3 || i == 4 || i == 6 || i == 7) {
            size_t stride = i == 6 ? 256 : i == 7 ? 64 : 2;
            assert(r[i].op == CC_REGION_APPEND && r[i].parent_bytes == stride * from.count);
            assert(r[i].bytes == stride * (to.count - from.count));
            c += r[i].parent_bytes;
        } else {
            assert(r[i].op == CC_REGION_REPLACE && r[i].parent_bytes == r[i].bytes);
        }
        assert(r[i].data == snapshot + c);
        c += r[i].bytes;
    }
    assert(p == (qsa ? sizeof(prefix) : sizeof(base)));
    assert(c == (qsa ? sizeof(extended) : sizeof(child)));
    ++forks_seen;
    return reject ? -1 : 0;
}

static uint64_t save(const Q4Region *layout, int changed_id) {
    uint8_t host[sizeof(base)];
    cc_result hit = q4_region_match(NULL, ids, 3, host, sizeof(host), 0);
    assert(hit.tokens == 2 && !memcmp(host, base, sizeof(base)));
    ids[1] += changed_id;
    uint64_t rc = q4_region_put(NULL, ids, 3, child, sizeof(child), hit.tokens, layout, 5);
    ids[1] -= changed_id;
    return rc;
}

static uint64_t save_indexed(uint64_t tokens, uint64_t n, uint64_t profile) {
    uint8_t host[sizeof(prefix)];
    *(Q4Header *)prefix = (Q4Header){4, {3, 4}, profile};
    *(Q4Header *)extended = (Q4Header){tokens, {7, 8}, profile};
    cc_result hit = q4_region_match(NULL, ids, 8, host, sizeof(host), 0);
    assert(hit.tokens == 4 && !memcmp(host, prefix, sizeof(prefix)));
    return q4_region_put(NULL, ids, tokens, extended, FIXED + tokens * STRIDE, hit.tokens, indexed, n);
}

int main(void) {
    uint8_t left[139] = {0}, right[141] = {0};
    for (size_t i = 0; i < 138; ++i) {
        right[i + 3] = 1;
        assert(same_history(left + 1, right + 3, i));
        assert(!same_history(left + 1, right + 3, 138));
        right[i + 3] = 0;
    }
    assert(save(plan, 0) && forks_seen == 1 && !puts_seen);
    assert(!save(plan, 1) && !puts_seen);
    child[32] ^= 1;
    assert(save(plan, 0) && puts_seen == 1);
    child[32] ^= 1;
    child[38] ^= 1;
    assert(save(plan, 0) && puts_seen == 2);
    child[38] ^= 1;
    Q4Region invalid[5];
    memcpy(invalid, plan, sizeof(plan));
    invalid[2].stride = UINT64_MAX;
    assert(save(invalid, 0) && puts_seen == 3);
    invalid[2].stride = 1;
    assert(save(invalid, 0) && puts_seen == 4 && forks_seen == 1);
    uint64_t qsa = UINT64_C(1) << 59;
    uint64_t flags = (UINT64_C(1) << 63) | qsa | (1 << 16);
    uint64_t profile = flags | (UINT64_C(4096) << 41) | (4 << 24);
    assert(save_indexed(8, 7, profile) && forks_seen == 2 && puts_seen == 4);
    reject = 1;
    assert(!save_indexed(8, 7, profile) && forks_seen == 3 && puts_seen == 4);
    reject = 0;
    size_t raw = FIXED + 8 * 4, pool = raw + 8 * 256;
    extended[raw + 4 * 256 - 1] = 1;
    assert(save_indexed(8, 7, profile) && puts_seen == 5);
    extended[raw + 4 * 256 - 1] = 0;
    extended[pool + 255] = 1;
    assert(save_indexed(8, 7, profile) && puts_seen == 6);
    extended[pool + 255] = 0;
    assert(save_indexed(7, 7, profile) && puts_seen == 7);
    assert(save_indexed(8, 7, profile ^ qsa) && puts_seen == 8);
    assert(save_indexed(8, 7, profile ^ (1 << 16)) && puts_seen == 9);
    assert(save_indexed(8, 5, profile) && puts_seen == 10);
    assert(save_indexed(8, 259, profile) && puts_seen == 11 && forks_seen == 3);
    uint64_t unaligned = flags | (UINT64_C(4096) << 41) | (2 << 24);
    uint64_t too_short = flags | (UINT64_C(4) << 41) | (4 << 24);
    assert(save_indexed(8, 7, unaligned) && puts_seen == 12);
    assert(save_indexed(8, 7, too_short) && puts_seen == 13);
    assert(!q4_region_put(NULL, ids, 65537, extended, sizeof(extended), 4, indexed, 7));
    assert(forks_seen == 3 && puts_seen == 13);
#ifdef Q4_STREAM
    /* Both the non-temporal path and ordinary unaligned fallback must
       copy the partial last line without touching the guard bytes. */
    _Alignas(64) uint8_t staging[sizeof(prefix) + 66];
    for (unsigned offset = 64; offset <= 65; ++offset) {
        memset(staging, 0x42, sizeof(staging));
        cc_result got = q4_region_match(NULL, ids, 8, staging + offset, sizeof(prefix), 0);
        assert(got.bytes == sizeof(prefix) && !memcmp(staging + offset, prefix, sizeof(prefix)));
        assert(staging[offset - 1] == 0x42 && staging[offset + sizeof(prefix)] == 0x42);
    }
#endif
    /* Poison all four unchanged spans; a whole put would expose holes. */
    assert(save_indexed(8, 7, profile) == 2);
    memset(extended + 29, 0xa5, 8);
    memset(extended + 45, 0xa5, 8);
    memset(extended + raw, 0xa5, 4 * 256);
    memset(extended + pool, 0xa5, 4 * 64);
    assert(q4_partial_put(NULL, ids, 8, extended, sizeof(extended), 4, indexed, 7) == 2);
    assert(!q4_partial_put(NULL, ids, 8, extended, sizeof(extended), 0, indexed, 7));
    assert(!q4_partial_put(NULL, ids, 8, extended, sizeof(extended), 4, indexed, 5));
    assert(!q4_partial_put(NULL, ids, 8, extended, sizeof(extended)-1, 4, indexed, 7));
    ids[1]++;
    assert(!q4_partial_put(NULL, ids, 8, extended, sizeof(extended), 4, indexed, 7));
    assert(forks_seen == 5 && puts_seen == 13);
    puts("Q4 plan OK: K/V, recurrent state, raw and pooled QSA, rewrites, bounds and rejection");
    return 0;
}
