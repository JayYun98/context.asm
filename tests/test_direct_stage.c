#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../llm-asm/q4_regions.c"

enum { P = 4096, FIXED = 3 * P - 4 * 4, STRIDE = 4 + 256 + 64 };
static const uint8_t domain[32] = {17};
static const uint32_t ids[] = {1, 2, 3, 4, 5, 6, 7, 8};
static const Q4Region plan[] = {
    {1, 0, 2}, {2, 0, 2}, {3, FIXED - sizeof(Q4Header), 0},
    {4, 0, 256}, {5, 0, 64}
};
uint64_t q4_profile = (UINT64_C(1) << 63) | (UINT64_C(1) << 59) |
                      (UINT64_C(4096) << 41) | (4 << 24) | (1 << 16);
static uint8_t base[FIXED + 4 * STRIDE], host[FIXED + 8 * STRIDE];

static void extension(void) {
    cc_options opts = {2, 5 * P, P, 8 * P, 0, CC_IO_WORKER};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && cc_put(c, ids, 4, base, sizeof base));
    assert(!q4_region_match(c, ids, 8, host, sizeof host, 1).tokens);
    memset(host, 0x5a, sizeof host);
    assert(!q4_region_match(c, ids, 4, host, sizeof base - 1, 1).tokens);
    assert(cc_tier(c) == CC_MISS && host[sizeof base - 1] == 0x5a);
    cc_result hit = q4_region_match(c, ids, 8, host, sizeof base, 0);
    assert(hit.tokens == 4 && hit.bytes == sizeof base && !memcmp(host, base, sizeof base));
    assert(host[sizeof base] == 0x5a && cc_tier(c) == CC_RAM);

    uint8_t want[sizeof host];
    memset(want, 0x71, sizeof want);
    *(Q4Header *)want = (Q4Header){8, {7, 8}, q4_profile};
    memcpy(host, want, sizeof host);
#ifdef Q4_AUDIT
    assert(q4_region_source() && !memcmp(q4_region_source(), base, sizeof base));
#endif
    size_t offset = sizeof(Q4Header);
    for (size_t i = 0; i < 5; ++i) {
        size_t keep = 4 * plan[i].stride;
        memset(host + offset, 0xa5, keep);
        memset(want + offset, 0x36, keep);
        offset += plan[i].fixed + 2 * keep;
    }
    assert(offset == sizeof host);
    ((Q4Header *)host)->profile ^= 1;
    assert(!q4_partial_put(c, ids, 8, host, sizeof host, 4, plan, 5));
    ((Q4Header *)host)->profile ^= 1;
    assert(q4_partial_put(c, ids, 8, host, sizeof host, 4, plan, 5) == 2);
    assert(q4_region_match(c, ids, 8, host, sizeof host, 1).bytes == sizeof host);
    assert(!memcmp(host, want, sizeof want));

    q4_profile ^= 1;
    assert(!q4_region_match(c, ids, 8, host, sizeof host, 1).tokens);
    assert(!q4_region_source());
    q4_profile ^= 1;
    assert(cc_put(c, ids, 4, base, sizeof(Q4Header) - 1));
    assert(!q4_region_match(c, ids, 4, host, sizeof host, 1).tokens);
    assert(!cc_destroy(c));
}

static void damaged_file(int unique) {
    /* One mixed/repeated layout, one four-page contiguous read. */
    if (unique) base[2 * P] ^= 1;
    char path[] = "build/direct-stage-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_DIRECTORY | O_RDONLY);
    cc_options opts = {2, 5 * P, P, 0, 4 * P, CC_IO_WORKER};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(dir >= 0 && c && cc_bind(c, dir, opts.slots));
    assert(cc_put(c, ids, 4, base, sizeof base) && !cc_status(c));
    int fd = openat(dir, "ctx.pages", O_RDWR);
    uint8_t last;
    size_t at = unique ? P : 2 * P;
    assert(fd >= 0 && pread(fd, &last, 1, at) == 1 && last == base[unique ? P : 3 * P]);
    assert(pwrite(fd, "!", 1, at) == 1);
    memset(host, 0x5a, sizeof host);
    assert(!q4_region_match(c, ids, 8, host, sizeof host, 0).tokens);
    assert(cc_tier(c) == CC_MISS && !q4_region_source());
    assert(!q4_partial_put(c, ids, 8, host, sizeof host, 4, plan, 5));
    assert(!cc_key_size(c, (cc_span){ids, 8}));
    memset(host, 0x5a, sizeof host);
    assert(!cc_match(c, ids, 8, host, sizeof host).tokens);
    for (size_t i = 0; i < sizeof host; ++i) assert(host[i] == 0x5a);
    assert(pwrite(fd, &last, 1, at) == 1 && !close(fd));
    assert(q4_region_match(c, ids, 4, host, sizeof host, 1).bytes == sizeof base);
    assert(cc_tier(c) == CC_FILE && !memcmp(host, base, sizeof base));
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(path));
    if (unique) base[2 * P] ^= 1;
}

static void plain(void) {
    q4_profile &= ~(UINT64_C(1) << 59);
    ((Q4Header *)base)->profile = q4_profile;
    cc_options opts = {2, 5 * P, P, 8 * P, 0, CC_IO_WORKER};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && cc_put(c, ids, 4, base, FIXED + 16));
    assert(q4_region_match(c, ids, 8, host, sizeof host, 0).tokens == 4);
    assert(!memcmp(host, base, FIXED + 16));
    *(Q4Header *)host = (Q4Header){8, {7, 8}, q4_profile};
    memset(host + sizeof(Q4Header), 0x36, FIXED + 32 - sizeof(Q4Header));
    assert(q4_region_source() && !memcmp(q4_region_source(), base, FIXED + 16));
    assert(q4_region_put(c, ids, 8, host, FIXED + 32, 4, plan, 3) == 2);
    assert(!cc_destroy(c));
}

int main(void) {
    memset(base, 0x36, sizeof base);
    *(Q4Header *)base = (Q4Header){4, {3, 4}, q4_profile};
    extension();
    damaged_file(0);
    damaged_file(1);
    plain();
    puts("direct stage OK: exact/prefix, partial extension, rejection, recovery, plain borrow");
    return 0;
}
