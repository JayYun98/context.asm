#include "paged.h"
#ifdef Q4_STREAM
#include <emmintrin.h>
#endif

enum { MAX_LAYERS = 64, MAX_DESCRIPTORS = 4 * MAX_LAYERS + 1, MAX_SEQ = 65536 };

typedef struct {
    uint64_t device, fixed, stride;
} Q4Region;

typedef struct __attribute__((packed, may_alias)) {
    uint64_t position;
    uint32_t ple_prev[2];
    uint64_t profile;
} Q4Header;

#ifdef Q4_DIRECT
extern uint64_t q4_profile;
cc_result pc_stage(cc_cache *, const uint32_t *, uint64_t, uint8_t *, uint64_t,
                   int, const void **) __attribute__((visibility("hidden")));
#endif

static struct {
#ifdef Q4_DIRECT
    Q4Header header;
#endif
    const void *payload;
    cc_result hit;
    uint32_t ids[MAX_SEQ];
} parent;

static void copy_borrowed(uint8_t *host, uint64_t bytes) {
    const uint8_t *src = parent.payload;
    uint64_t i = 0;
#ifdef Q4_STREAM
    /* Write complete cache lines once. The GPU consumes this staging
       buffer next; don't evict the borrowed checkpoint from CPU caches. */
    if (bytes >= 64 && !((uintptr_t)host & 63)) {
        for (; i <= bytes - 64; i += 64) {
            for (unsigned j = 0; j < 64; j += 16) {
                __m128i v = _mm_loadu_si128((const __m128i *)(src + i + j));
                _mm_stream_si128((__m128i *)(host + i + j), v);
            }
        }
        _mm_sfence();
    }
#endif
    for (; i < bytes; ++i) host[i] = src[i];
}

cc_result q4_region_match(cc_cache *cache, const uint32_t *ids, uint64_t count,
                          uint8_t *host, uint64_t capacity, int exact) {
#ifdef Q4_DIRECT
    if ((q4_profile >> 59) & 1) {
        parent.payload = 0;
        const void **audit = 0;
#ifdef Q4_AUDIT
        audit = &parent.payload;
#endif
        parent.hit = pc_stage(cache, ids, count, host, capacity, exact, audit);
        const Q4Header *header = (const void *)host;
        if (parent.hit.bytes < sizeof(*header) || parent.hit.tokens > MAX_SEQ ||
            header->position != parent.hit.tokens || header->profile != q4_profile) {
            parent.payload = 0;
            parent.hit = (cc_result){0, 0};
        } else {
            parent.header = *header;
        }
    } else
#endif
    {
        parent.hit = exact ? cc_borrow_exact(cache, ids, count, &parent.payload)
                           : cc_borrow(cache, ids, count, &parent.payload);
        if (parent.hit.bytes > capacity || parent.hit.tokens > MAX_SEQ)
            parent.hit = (cc_result){0, 0};
        copy_borrowed(host, parent.hit.bytes);
    }
    for (uint64_t i = 0; i < parent.hit.tokens; ++i) parent.ids[i] = ids[i];
    return parent.hit;
}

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
                     const uint8_t *child, uint64_t bytes, uint64_t count, int partial) {
    const Q4Header *old = parent.payload, *next = (const void *)child;
#ifdef Q4_DIRECT
    if ((q4_profile >> 59) & 1) {
        if (!partial) return 0;
        old = &parent.header;
    }
#endif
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
    if ((partial && !indexed) || indexed != (trunk < n)) return 0;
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
            if (!partial && !same_history(src + p, child + c, keep)) return 0;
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

static uint64_t put(cc_cache *cache, const uint32_t *ids, uint64_t count,
                    const uint8_t *child, uint64_t bytes, uint64_t restored,
                    const Q4Region *plan, uint64_t n, int partial) {
    if (!count || count > MAX_SEQ) return 0;
    if (!restored) return partial ? 0 : cc_put(cache, ids, count, child, bytes);
    if (restored != parent.hit.tokens || restored >= count) return 0;
    for (uint64_t i = 0; i < restored; ++i)
        if (parent.ids[i] != ids[i]) return 0;

    cc_region regions[1 + MAX_DESCRIPTORS];
    if (!plan || !(n & 1) || n > MAX_DESCRIPTORS ||
        !partition(regions, plan, n, child, bytes, count, partial))
        return partial ? 0 : cc_put(cache, ids, count, child, bytes);
    return cc_capture_regions(cache, (cc_span){parent.ids, restored}, (cc_span){ids, count},
                              regions, n + 1) == 0 ? 2 : 0;
}

uint64_t q4_region_put(cc_cache *cache, const uint32_t *ids, uint64_t count,
                       const uint8_t *child, uint64_t bytes, uint64_t restored,
                       const Q4Region *plan, uint64_t n) {
    return put(cache, ids, count, child, bytes, restored, plan, n, 0);
}

/* A partial buffer is never a valid fallback payload. Only the controller
   that skipped DMA may select this entry point. */
uint64_t q4_partial_put(cc_cache *cache, const uint32_t *ids, uint64_t count,
                        const uint8_t *child, uint64_t bytes, uint64_t restored,
                        const Q4Region *plan, uint64_t n) {
    return put(cache, ids, count, child, bytes, restored, plan, n, 1);
}
