/* Consumer test: the linker sees only the published header and shared library. */
#include "context.h"
#include <assert.h>
#include <stddef.h>
#include <string.h>

_Static_assert(sizeof(cc_result) == 16 && offsetof(cc_result, bytes) == 8, "cc_result ABI");
_Static_assert(sizeof(cc_span) == 16 && offsetof(cc_span, count) == 8, "cc_span ABI");
_Static_assert(CC_ABI_VERSION == 1 && CC_RECORD_VERSION == 1, "v1 consumer");

struct source {
    const char *data;
    uint64_t written;
    unsigned calls;
};

static uint64_t encode(void *user, void *dst, uint64_t n) {
    struct source *s = user;
    ++s->calls;
    assert(n == 5);
    memcpy(dst, s->data, n);
    return s->written;
}

int main(void) {
    const uint32_t a[] = {23, 7, 19, 81}, b[] = {18};
    const uint8_t domain[CC_DOMAIN_BYTES] = {12};
    const void *view;
    struct source s = {"A\0BC!", 5, 0};
    assert(cc_abi_version() == 1 && cc_record_version() == 1);
    cc_cache *cache = cc_create(1, CC_HEADER_BYTES + 3 * 4 + 5, domain);
    assert(cache);
    assert(!cc_capture(cache, a, 4, &s, 5, encode));
    assert(!cc_capture(cache, a, 3, &s, 5, NULL));
    assert(s.calls == 0);
    assert(cc_capture(cache, a, 3, &s, 5, encode) && s.calls == 1);
    cc_result hit = cc_borrow(cache, a, 4, &view);
    assert(hit.tokens == 3 && hit.bytes == 5 && cc_tier(cache) == CC_RAM);
    assert(!memcmp(view, "A\0BC!", 5));
    assert(!cc_borrow_exact(cache, a, 4, &view).tokens && !view);
    assert(cc_borrow_exact(cache, a, 3, &view).tokens == 3);
    assert(!memcmp(view, "A\0BC!", 5));

    /* Failed replacement and failed eviction must both preserve the old slot. */
    s.data = "other";
    s.written = 4;
    assert(!cc_capture(cache, a, 3, &s, 5, encode));
    s.written = 6;
    assert(!cc_capture(cache, b, 1, &s, 5, encode));
    assert(s.calls == 3);
    hit = cc_borrow(cache, b, 1, &view);
    assert(!view && !hit.tokens && !hit.bytes && cc_tier(cache) == CC_MISS);
    char copied[5];
    hit = cc_match(cache, a, 4, copied, sizeof copied);
    assert(hit.tokens == 3 && hit.bytes == 5 && !memcmp(copied, "A\0BC!", 5));
    assert(cc_destroy(cache) == 0);
    return 0;
}
