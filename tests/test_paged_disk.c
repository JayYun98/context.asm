#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { P = 4096, N = P * 4 };
static uint8_t domain[32] = {7, 11};
static const uint32_t a[] = {13, 33, 45, 91}, b[] = {42, 33, 14, 9};
static cc_options opt = {4, N + 512, P, P * 2, P * 6, CC_IO_AUTO};

static cc_cache *open_pool(int dir) {
    cc_cache *c = cc_create_paged(&opt, domain);
    assert(c && cc_bind(c, dir, opt.slots));
    return c;
}

static cc_metrics stats(cc_cache *c) {
    cc_metrics m;
    assert(!cc_metrics_read(c, &m));
    return m;
}

static void read_state(cc_cache *c, const uint32_t *key, int n, const void *want) {
    uint8_t buf[N + 128];
    cc_result r = cc_match(c, key, 4, buf, sizeof buf);
    assert(r.tokens == (unsigned)n && r.bytes == N && !memcmp(buf, want, N));
    assert(stats(c).ram_bytes <= opt.ram_bytes && stats(c).storage_bytes <= opt.storage_bytes);
}

int main(void) {
    char folder[] = "/tmp/paged-XXXXXX";
    assert(mkdtemp(folder));
    int dir = open(folder, O_RDONLY | O_DIRECTORY);
    assert(dir >= 0);
    uint8_t original[N] = {0}, changed[N];
    for (int i = 0; i < 4; ++i) original[i*P] = i + 1;
    memcpy(changed, original, N);
    changed[P + 42] = 21;
    cc_cache *c = open_pool(dir), *other = cc_create_paged(&opt, domain);
    assert(!cc_bind(other, dir, opt.slots) && cc_status(other) == -EWOULDBLOCK);
    assert(cc_put(c, a, 2, original, N) && !cc_status(c));
    assert(stats(c).written_bytes == N);
    cc_catalog info;
    cc_cache *reader = c;
    assert(cc_open_catalog(dir, &info, &reader) == -EWOULDBLOCK && !reader);
    assert(!cc_destroy(c));
    c = open_pool(dir);
    assert(!stats(c).ram_bytes && !stats(c).read_bytes);
    cc_edit edit = {P + 42, 1, changed + P + 42};
    assert(!cc_fork(c, (cc_span){a,2}, (cc_span){b,3}, N, &edit, 1));
    cc_metrics m = stats(c);
    assert(m.unique_pages == 5 && m.references == 8 && m.written_bytes == P && m.read_bytes == P);
    assert(!cc_destroy(c));
    assert(!cc_open_catalog(dir, &info, &reader));
    assert(info.entries == 2 && info.generation == 2 && !memcmp(info.domain, domain, 32));
    assert(!stats(reader).read_bytes && !stats(reader).ram_limit);
    cc_cache *another = NULL;
    assert(!cc_open_catalog(dir, &info, &another) && !cc_destroy(another));
    assert(!cc_bind(other, dir, opt.slots) && cc_status(other) == -EWOULDBLOCK);
    cc_span k;
    uint64_t n;
    assert(!cc_key_at(reader, 0, &k, &n) && n == N);
    assert(k.count == 2 && !memcmp(k.ids, a, 8));
    assert(!cc_key_at(reader, 1, &k, &n) && k.count == 3 && !memcmp(k.ids, b, 12));
    assert(cc_key_at(reader, 2, &k, &n) == -ENOENT);
    assert(!cc_put(reader, b, 3, original, N) && cc_status(reader) == -EROFS);
    assert(cc_fork(reader, k, k, N, NULL, 0) == -EROFS);
    assert(cc_flush(reader, b, 3) == -EROFS && !cc_bind(reader, 0, 0));
    read_state(reader, b, 3, changed);
    assert(!stats(reader).ram_bytes && !cc_destroy(reader));
    c = open_pool(dir);
    read_state(c, a, 2, original);
    read_state(c, b, 3, changed);
    assert(cc_tier(c) == CC_MIXED && stats(c).mixed_hits == 1);

    /* Force catalog publication failure after the new page was written. */
    assert(!mkdirat(dir, ".ctx.index.next", 0700));
    changed[17] = 123;
    assert(!cc_put(c, a, 2, changed, N));
    changed[17] = 0;
    assert(cc_status(c) < 0);
    assert(stats(c).written_bytes == P);
    assert(!unlinkat(dir, ".ctx.index.next", AT_REMOVEDIR));
    read_state(c, a, 2, original);
    assert(!cc_destroy(c));
    c = open_pool(dir);
    read_state(c, a, 2, original);
    read_state(c, b, 3, changed);
    assert(!cc_destroy(c));

    uint8_t wrong[32] = {99};
    cc_cache *foreign = cc_create_paged(&opt, wrong);
    assert(!cc_bind(foreign, dir, opt.slots) && cc_status(foreign) == -EXDEV);
    assert(!cc_destroy(foreign));
    assert(cc_bind(other, dir, opt.slots));
    read_state(other, a, 2, original);
    assert(!cc_destroy(other));
    int fd = openat(dir, "ctx.pages", O_RDWR);
    assert(fd >= 0 && pwrite(fd, "X", 1, 8) == 1 && !close(fd));
    c = open_pool(dir);
    assert(!cc_match(c, a, 2, changed, N).tokens && stats(c).rejected == 1);
    cc_edit damaged = {42, 1, original};
    assert(cc_fork(c, (cc_span){a,2}, (cc_span){b,4}, N, &damaged, 1) == -EBADMSG);
    assert(stats(c).checkpoints == 2 && stats(c).written_bytes == 0);
    assert(stats(c).ram_bytes <= opt.ram_bytes);
    uint64_t before = stats(c).read_bytes;
    memcpy(changed, original, N);
    memset(changed, 0x77, P * 2);
    cc_edit replace = {0, P * 2, changed};
    assert(!cc_fork(c, (cc_span){a,2}, (cc_span){a,4}, N, &replace, 1));
    assert(stats(c).read_bytes == before && stats(c).written_bytes == P);
    assert(!cc_destroy(c));
    c = open_pool(dir);
    read_state(c, a, 4, changed);
    assert(!cc_destroy(c));
    fd = openat(dir, "ctx.index", O_RDWR);
    assert(fd >= 0 && !ftruncate(fd, 96) && !close(fd));
    assert(cc_open_catalog(dir, &info, &reader) == -EBADMSG && !reader);
    c = cc_create_paged(&opt, domain);
    assert(!cc_bind(c, dir, opt.slots) && cc_status(c) == -EBADMSG);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
    assert(!close(dir) && !rmdir(folder));
    puts("paged disk: 4-page cold fork read 1/wrote 1, restart, budgets, lock, rollback and corruption OK");
}
