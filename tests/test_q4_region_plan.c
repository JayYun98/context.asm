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
static uint32_t ids[] = {1, 2, 3};
static int puts_seen, forks_seen;

cc_result cc_borrow(cc_cache *cache, const uint32_t *key, uint64_t count, const void **out) {
    assert(!cache && key == ids && count == 3);
    *out = base;
    return (cc_result){2, sizeof(base)};
}

uint64_t cc_put(cc_cache *cache, const uint32_t *key, uint64_t count,
                const void *payload, uint64_t bytes) {
    assert(!cache && key == ids && count == 3 && payload == child && bytes == sizeof(child));
    ++puts_seen;
    return 1;
}

int64_t cc_capture_regions(cc_cache *cache, cc_span from, cc_span to,
                           const cc_region *r, uint64_t count) {
    assert(!cache && from.count == 2 && !memcmp(from.ids, ids, 8));
    assert(to.count == 3 && to.ids == ids && count == 6);
    size_t p = 0, c = 0;
    for (size_t i = 0; i < count; ++i) {
        assert(r[i].parent_offset == p);
        p += r[i].parent_bytes;
        if (i == 3 || i == 4) {
            assert(r[i].op == CC_REGION_APPEND && r[i].parent_bytes == 4 && r[i].bytes == 2);
            c += 4;
        } else {
            assert(r[i].op == CC_REGION_REPLACE && r[i].parent_bytes == r[i].bytes);
        }
        assert(r[i].data == child + c);
        c += r[i].bytes;
    }
    assert(p == sizeof(base) && c == sizeof(child));
    ++forks_seen;
    return 0;
}

static uint64_t save(const Q4Region *layout, int changed_id) {
    uint8_t host[sizeof(base)];
    cc_result hit = q4_region_match(NULL, ids, 3, host, sizeof(host));
    assert(hit.tokens == 2 && !memcmp(host, base, sizeof(base)));
    ids[1] += changed_id;
    uint64_t rc = q4_region_put(NULL, ids, 3, child, sizeof(child), hit.tokens, layout, 2);
    ids[1] -= changed_id;
    return rc;
}

int main(void) {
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
    puts("Q4 plan OK: replacement, append, changed IDs, rewritten K/V and unsupported layout");
    return 0;
}
