/* Profile one adapter call at a time, excluding startup and device audit. */
#define HOST_ADAPTER
#include "host_profile.h"
#define q4_region_match internal_match
#define q4_region_put internal_put
#define q4_partial_put internal_partial
#include "llm-asm/q4_regions.c"
#undef q4_region_match
#undef q4_region_put
#undef q4_partial_put

Sample host_samples[SAMPLES];

static void reset_samples(void) {
    for (unsigned i = 0; i < SAMPLES; ++i) host_samples[i] = (Sample){0};
}

static void report(unsigned phase) {
    /* One file per worker. Write the phase and sample array to FD 5. */
    uint64_t code = phase;
    if (os(__NR_write, 5, (long)&code, sizeof(code), 0, 0, 0) != sizeof(code) ||
        os(__NR_write, 5, (long)host_samples, sizeof(host_samples), 0, 0, 0) != sizeof(host_samples))
        __builtin_trap();
}

cc_result q4_region_match(cc_cache *cache, const uint32_t *ids, uint64_t count,
                          uint8_t *host, uint64_t capacity, int exact) {
    reset_samples();
    cc_result hit = internal_match(cache, ids, count, host, capacity, exact);
    report(1);
    return hit;
}

uint64_t q4_region_put(cc_cache *cache, const uint32_t *ids, uint64_t count,
                       const uint8_t *child, uint64_t bytes, uint64_t restored,
                       const Q4Region *plan, uint64_t n) {
    reset_samples();
    uint64_t rc = internal_put(cache, ids, count, child, bytes, restored, plan, n);
    report(4);
    return rc;
}

uint64_t q4_partial_put(cc_cache *cache, const uint32_t *ids, uint64_t count,
                       const uint8_t *child, uint64_t bytes, uint64_t restored,
                       const Q4Region *plan, uint64_t n) {
    reset_samples();
    uint64_t rc = internal_partial(cache, ids, count, child, bytes, restored, plan, n);
    report(4);
    return rc;
}
