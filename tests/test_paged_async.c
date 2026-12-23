#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { PAGE = 4096, BYTES = 22 * PAGE - 3 };
static const uint32_t key[] = {17, 31, 43};
static uint8_t data[BYTES];
static const uint8_t domain[32] = {1};
static cc_options options = {2, BYTES + 128, PAGE, 24 * PAGE, 48 * PAGE, CC_IO_AUTO};

static cc_cache *attached(int fd) {
    cc_cache *c = cc_create_paged(&options, domain);
    assert(c && cc_bind(c, fd, options.slots));
    return c;
}

static cc_metrics stats(cc_cache *c) {
    cc_metrics m;
    assert(!cc_metrics_read(c, &m));
    return m;
}

static void check(uint64_t mode) {
    char folder[] = "/tmp/read-XXXXXX";
    assert(mkdtemp(folder));
    int fd = open(folder, O_RDONLY | O_DIRECTORY);
    assert(fd >= 0);
    options.io = mode;
    cc_cache *c = attached(fd);
    for (size_t i = 0; i < BYTES; ++i) data[i] = (i / PAGE) % 20;
    assert(cc_put(c, key, 2, data, BYTES) && !cc_status(c));
    assert(!cc_destroy(c));
    c = attached(fd);
    assert(cc_prefetch(c, key, 3));
    assert(!cc_submit_exact(c, key, 3));
    assert(!stats(c).worker_reads && !stats(c).ring_reads);
    uint32_t ids[3];
    memcpy(ids, key, sizeof ids);
    assert(cc_submit(c, ids, 3));
    memset(ids, 0, sizeof ids);
    assert(!cc_submit(c, key, 3));
    int64_t result = cc_complete(c, 0);
    if (result == -EAGAIN) result = cc_complete(c, 1);
    assert(result == 2 && !cc_complete(c, 1));
    cc_metrics m = stats(c);
    assert(m.unique_pages == 21 && m.references == 22);
    assert(m.ring_reads + m.worker_reads == m.unique_pages);
    if (mode == CC_IO_RING) assert(m.ring_reads == m.unique_pages && !m.ring_error);
    if (mode == CC_IO_WORKER) assert(m.worker_reads == m.unique_pages && !m.ring_reads);
    printf("async mode=%lu ring=%lu worker=%lu ring_error=%ld\n",
           mode, m.ring_reads, m.worker_reads, m.ring_error);
    const void *payload;
    cc_result r = cc_borrow(c, key, 3, &payload);
    assert(r.bytes == BYTES && !memcmp(payload, data, BYTES));
    assert(cc_tier(c) == CC_RAM && !cc_submit(c, key, 3));
    assert(!cc_destroy(c));

    c = attached(fd);
    assert(cc_submit(c, key, 3));
    data[PAGE] = 98;
    assert(cc_put(c, key, 2, data, BYTES));
    assert(!cc_complete(c, 1) && stats(c).discarded == 1);
    assert(cc_borrow(c, key, 3, &payload).bytes == BYTES && !memcmp(data, payload, BYTES));
    assert(!cc_destroy(c));

    c = attached(fd);
    assert(cc_submit_exact(c, key, 2));
    data[2 * PAGE] ^= 1;
    cc_put_item group[] = {{{key, 2}, data, BYTES}, {{key + 2, 1}, data, PAGE}};
    assert(!cc_put_many(c, group, 2) && !cc_status(c));
    assert(!cc_complete(c, 1) && stats(c).discarded == 1);
    assert(cc_borrow_exact(c, key, 2, &payload).bytes == BYTES && !memcmp(data, payload, BYTES));
    assert(cc_borrow_exact(c, key + 2, 1, &payload).bytes == PAGE && !memcmp(data, payload, PAGE));
    assert(!cc_destroy(c));

    c = attached(fd);
    assert(cc_submit_exact(c, key, 2));
    assert(cc_bind(c, 0, 0) && !cc_complete(c, 1));
    assert(cc_bind(c, fd, options.slots));
    assert(cc_submit(c, key, 3));
    assert(!cc_destroy(c));
    int pack = openat(fd, "ctx.pages", O_RDWR);
    assert(pack >= 0 && !ftruncate(pack, PAGE + 12) && !close(pack));
    c = attached(fd);
    assert(cc_submit(c, key, 3) && !cc_complete(c, 1));
    assert(!stats(c).ram_bytes && stats(c).rejected == 1);
    assert(!cc_destroy(c));
    assert(!unlinkat(fd, "ctx.index", 0) && !unlinkat(fd, "ctx.pages", 0));
    assert(!close(fd) && !rmdir(folder));
}

int main(void) {
    check(CC_IO_AUTO);
    check(CC_IO_WORKER);
#ifdef REQUIRE_RING
    check(CC_IO_RING);
#endif
    return 0;
}
