/* db1c051: the single-owner ABI loop makes no other cache call between
   lookup and save. Only the host copy is overwritten by q4_transfer. */
#include "paged.h"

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
    uint32_t ids[65536];
} parent;

cc_result q4_region_match(cc_cache *cache, const uint32_t *ids, uint64_t count,
                          uint8_t *host, uint64_t capacity) {
    parent.hit = cc_borrow(cache, ids, count, &parent.payload);
    if (parent.hit.bytes > capacity || parent.hit.tokens > 65536)
        return (cc_result){0, 0};
    for (uint64_t i = 0; i < parent.hit.tokens; ++i) parent.ids[i] = ids[i];
    const uint8_t *src = parent.payload;
    for (uint64_t i = 0; i < parent.hit.bytes; ++i) host[i] = src[i];
    return parent.hit;
}

static int partition(cc_region *out, const Q4Region *plan, uint64_t n,
                     const uint8_t *child, uint64_t bytes, uint64_t count) {
    const Q4Header *old = parent.payload, *next = (const void *)child;
    if (parent.hit.bytes < sizeof(*old) || bytes < sizeof(*next) ||
        old->position != parent.hit.tokens || next->position != count ||
        old->profile != next->profile) return 0;

    uint64_t p = sizeof(*old), c = sizeof(*next);
    out[0] = (cc_region){CC_REGION_REPLACE, 0, p, child, c};
    const uint8_t *src = parent.payload;
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t fixed = plan[i].fixed, stride = plan[i].stride;
        if (stride) {
            if (fixed || stride > (bytes - c) / count) return 0;
            uint64_t keep = stride * parent.hit.tokens, total = stride * count;
            if (keep > parent.hit.bytes - p) return 0;
            for (uint64_t j = 0; j < keep; ++j)
                if (src[p + j] != child[c + j]) return 0;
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
                       const Q4Region *plan, uint64_t layers) {
    if (!restored) return cc_put(cache, ids, count, child, bytes);
    if (restored != parent.hit.tokens || restored >= count || restored > 65536) return 0;
    for (uint64_t i = 0; i < restored; ++i)
        if (parent.ids[i] != ids[i]) return 0;

    cc_region regions[1 + 2 * 64 + 1];
    uint64_t n = 2 * layers + 1;
    if (!layers || layers > 64 || !partition(regions, plan, n, child, bytes, count))
        return cc_put(cache, ids, count, child, bytes);
    return cc_capture_regions(cache, (cc_span){parent.ids, restored}, (cc_span){ids, count},
                              regions, n + 1) == 0;
}
