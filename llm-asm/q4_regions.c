/* cc_borrow expires at the next cache operation. Only the host copy
   may be overwritten between lookup and save in the serial ABI loop. */
#include "paged.h"

enum { MAX_LAYERS = 64, MAX_DESCRIPTORS = 4 * MAX_LAYERS + 1, MAX_SEQ = 65536 };

typedef struct {
    uint64_t device, fixed, stride;
} Q4Region;

typedef struct __attribute__((packed, may_alias)) {
    uint64_t position;
    uint32_t ple_prev[2];
    uint64_t profile;
} Q4Header;

static struct {
    const void *payload;
    cc_result hit;
    uint32_t ids[MAX_SEQ];
} parent;

cc_result q4_region_match(cc_cache *cache, const uint32_t *ids, uint64_t count,
                          uint8_t *host, uint64_t capacity, int exact) {
    parent.hit = exact ? cc_borrow_exact(cache, ids, count, &parent.payload)
                       : cc_borrow(cache, ids, count, &parent.payload);
    if (parent.hit.bytes > capacity || parent.hit.tokens > MAX_SEQ)
        parent.hit = (cc_result){0, 0};
    for (uint64_t i = 0; i < parent.hit.tokens; ++i) parent.ids[i] = ids[i];
    const uint8_t *src = parent.payload;
    /* The dual-mapped staging area is disjoint from the cache. Keep
       the bound local so byte stores cannot force a reload per byte. */
    const uint64_t bytes = parent.hit.bytes;
    for (uint64_t i = 0; i < bytes; ++i) host[i] = src[i];
    return parent.hit;
}

/* Audit the same borrowed bytes without invalidating the extension parent. */
const void *q4_region_source(void) {
    return parent.payload;
}

/* Compare the preserved K/V and index history exactly. Load only complete
   blocks; a mismatching byte anywhere forces a whole snapshot. */
static int same_history(const uint8_t *a, const uint8_t *b, uint64_t bytes) {
    typedef uint64_t Block __attribute__((vector_size(16), aligned(1), may_alias));
    while (bytes >= 64) {
        const Block *x = (const Block *)a, *y = (const Block *)b;
        Block changed = (x[0] ^ y[0]) | (x[1] ^ y[1]) |
                        (x[2] ^ y[2]) | (x[3] ^ y[3]);
        if (changed[0] | changed[1]) return 0;
        a += 64;
        b += 64;
        bytes -= 64;
    }
    for (uint64_t i = 0; i < bytes; ++i)
        if (a[i] != b[i]) return 0;
    return 1;
}

static int partition(cc_region *out, const Q4Region *plan, uint64_t n,
                     const uint8_t *child, uint64_t bytes, uint64_t count) {
    const Q4Header *old = parent.payload, *next = (const void *)child;
    if (parent.hit.bytes < sizeof(*old) || bytes < sizeof(*next) ||
        old->position != parent.hit.tokens || next->position != count ||
        old->profile != next->profile) return 0;

    uint64_t trunk = n;
    while (trunk >= 3 && plan[trunk - 1].stride) {
        if (plan[trunk - 2].stride != 256 || plan[trunk - 1].stride != 64) return 0;
        trunk -= 2;
    }
    if (trunk < 3 || trunk > 2 * MAX_LAYERS + 1 || n - trunk > trunk - 1) return 0;
    int indexed = (next->profile >> 59) & 1;
    if (indexed != (trunk < n)) return 0;
    if (indexed) {
        uint64_t chunk = (next->profile >> 24) & 0x1ffff;
        uint64_t limit = (next->profile >> 41) & 0x1ffff;
        if (!(next->profile >> 63) || ((next->profile >> 16) & 255) != 1 ||
            !chunk || (chunk & 3) || old->position % chunk || count % chunk ||
            count > limit || limit > MAX_SEQ) return 0;
    }

    uint64_t p = sizeof(*old), c = sizeof(*next);
    out[0] = (cc_region){CC_REGION_REPLACE, 0, p, child, c};
    const uint8_t *src = parent.payload;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t fixed = plan[i].fixed, stride = plan[i].stride;
        if (stride) {
            if (fixed || stride > (bytes - c) / count) return 0;
            uint64_t keep = stride * parent.hit.tokens, total = stride * count;
            if (keep > parent.hit.bytes - p) return 0;
            if (!same_history(src + p, child + c, keep)) return 0;
            out[i + 1] = (cc_region){CC_REGION_APPEND, p, keep, child + c + keep, total - keep};
            p += keep;
            c += total;
        } else {
            if (!fixed || fixed > parent.hit.bytes - p || fixed > bytes - c) return 0;
            out[i + 1] = (cc_region){CC_REGION_REPLACE, p, fixed, child + c, fixed};
            p += fixed;
            c += fixed;
        }
    }
    return p == parent.hit.bytes && c == bytes;
}

uint64_t q4_region_put(cc_cache *cache, const uint32_t *ids, uint64_t count,
                       const uint8_t *child, uint64_t bytes, uint64_t restored,
                       const Q4Region *plan, uint64_t n) {
    if (!count || count > MAX_SEQ) return 0;
    if (!restored) return cc_put(cache, ids, count, child, bytes);
    if (restored != parent.hit.tokens || restored >= count) return 0;
    for (uint64_t i = 0; i < restored; ++i)
        if (parent.ids[i] != ids[i]) return 0;

    cc_region regions[1 + MAX_DESCRIPTORS];
    if (!plan || !(n & 1) || n > MAX_DESCRIPTORS ||
        !partition(regions, plan, n, child, bytes, count))
        return cc_put(cache, ids, count, child, bytes);
    return cc_capture_regions(cache, (cc_span){parent.ids, restored}, (cc_span){ids, count},
                              regions, n + 1) == 0 ? 2 : 0;
}
