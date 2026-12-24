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

static void check_full_groups(int dir) {
    enum { GROUP = 128 };
    const cc_options opts = {GROUP, P, P, 0, GROUP * P, CC_IO_AUTO};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && cc_bind(c, dir, GROUP));
    uint32_t ids[GROUP];
    cc_put_item items[GROUP];
    for (unsigned pass = 0; pass < 3; ++pass) {
        for (unsigned i = 0; i < GROUP; ++i) {
            ids[i] = pass * GROUP + i;
            items[i] = (cc_put_item){{ids + i, 1}, ids + i, sizeof(ids[i])};
        }
        assert(!cc_put_many(c, items, GROUP) && !cc_status(c));
        cc_metrics m = stats(c);
        assert(m.captures == (pass + 1) * GROUP && m.evictions == pass * GROUP);
        assert(m.checkpoints == GROUP && !m.ram_bytes && m.storage_bytes == GROUP * P);
    }
    assert(!cc_destroy(c));
    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.generation == 3 && info.entries == GROUP);
    for (unsigned i = 0; i < GROUP; ++i) {
        const void *data;
        assert(cc_borrow_exact(c, ids + i, 1, &data).bytes == sizeof(ids[i]));
        assert(!memcmp(data, ids + i, sizeof(ids[i])));
    }
    assert(!cc_destroy(c));
    c = cc_create_paged(&opts, domain);
    assert(c && cc_bind(c, dir, GROUP));
    uint32_t value = 1000;
    items[0].data = items[1].data = &value;
    assert(!cc_put_many(c, items, 2));
    value = 777;
    cc_metrics m = stats(c);
    assert(!m.ram_bytes && m.written_bytes == 4 && m.shared_pages == 1);
    for (unsigned i = 0; i < 2; ++i) {
        const void *data;
        uint32_t expected = 1000;
        assert(cc_borrow_exact(c, ids + i, 1, &data).bytes == sizeof(expected));
        assert(!memcmp(data, &expected, sizeof(expected)));
    }
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
}

static void check_batch_reuse(int dir) {
    const cc_options opts = {3, 2 * P, P, 0, P, CC_IO_AUTO};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && cc_bind(c, dir, 3));
    uint32_t ids[] = {1, 2, 3};
    uint8_t original[P - 1] = {1, 2}, temporary[P - 1];
    memcpy(temporary, original, sizeof(original));
    assert(cc_put(c, ids, 1, original, sizeof(original)));
    cc_put_item items[] = {
        {{ids + 1, 1}, temporary, sizeof(temporary)},
        {{ids + 2, 1}, "b", 1},
    };
    assert(cc_put_many(c, items, 2) == -ENOSPC);
    assert(stats(c).read_bytes == sizeof(original));
    /* The failed group lost ownership of its input. Revalidate the file
       once, then share that checked extent across both incoming keys. */
    temporary[0] ^= 1;
    items[0].data = items[1].data = original;
    items[1].bytes = sizeof(original);
    assert(!cc_put_many(c, items, 2));
    cc_metrics m = stats(c);
    assert(m.read_bytes == 2 * sizeof(original) && m.written_bytes == sizeof(original));
    assert(m.unique_pages == 1 && m.shared_pages == 2 && !m.ram_bytes);
    /* Matching metadata must not hide a damaged body on the next call. */
    int fd = openat(dir, "ctx.pages", O_RDWR);
    assert(fd >= 0 && pwrite(fd, "!", 1, 13) == 1 && !close(fd));
    assert(!cc_put_many(c, items, 2));
    assert(stats(c).written_bytes == 2 * sizeof(original));
    assert(!cc_destroy(c));
    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.entries == 2 && info.generation == 3);
    for (int i = 1; i <= 2; ++i) {
        const void *data;
        assert(cc_borrow_exact(c, ids + i, 1, &data).bytes == sizeof(original));
        assert(!memcmp(data, original, sizeof(original)));
    }
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
}

static void check_batch(int dir) {
    const cc_options opts = {4, P, P, P, 4 * P, CC_IO_WORKER};
    const uint32_t ids[] = {1, 2, 3, 4, 5};
    cc_put_item items[4];
    for (unsigned i = 0; i < 4; ++i)
        items[i] = (cc_put_item){{ids + i, 1}, &"abcd"[i], 1};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && cc_put_many(c, items, 4) == -EINVAL);
    assert(cc_bind(c, dir, opts.slots));
    assert(!cc_put_many(c, items, 4) && !cc_status(c));
    assert(cc_submit_exact(c, ids, 1));
    for (unsigned i = 0; i < 4; ++i) items[i].data = &"efgh"[i];
    cc_put_item invalid[] = {items[0], items[1]};
    invalid[1].bytes = UINT64_MAX;
    assert(cc_put_many(c, invalid, 2) == -EINVAL);
    invalid[1].bytes = P;
    assert(cc_put_many(c, invalid, 2) == -EINVAL);
    invalid[1] = items[0];
    assert(cc_put_many(c, invalid, 2) == -EINVAL);
    assert(cc_put_many(c, items, UINT64_MAX) == -ENOSPC);
    assert(stats(c).written_bytes == 4 && stats(c).captures == 4);
    assert(cc_complete(c, 1) == 1);
    assert(cc_submit_exact(c, ids + 1, 1));
    assert(!cc_put_many(c, items, 4) && !cc_status(c));
    assert(!cc_complete(c, 1));
    cc_metrics m = stats(c);
    assert(m.captures == 8 && !m.evictions && m.discarded == 1 && m.checkpoints == 4);
    assert(m.storage_bytes == 4 * P && m.ram_bytes == P && m.written_bytes == 8);
    assert(!cc_destroy(c));

    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.generation == 2 && info.entries == 4);
    assert(cc_put_many(c, items, 4) == -EROFS);
    const void *data;
    for (unsigned i = 0; i < 4; ++i) {
        assert(cc_borrow_exact(c, ids + i, 1, &data).bytes == 1);
        assert(!memcmp(data, items[i].data, 1));
    }
    assert(!cc_destroy(c));

    c = cc_create_paged(&opts, domain);
    assert(c && cc_bind(c, dir, opts.slots));
    assert(!cc_tier_limits(c, P, 0, 3 * P));
    assert(!cc_borrow_exact(c, ids, 1, &data).tokens);
    assert(cc_submit_exact(c, ids + 1, 1));
    for (unsigned i = 0; i < 4; ++i) items[i].data = &"ijkl"[i];
    assert(cc_put_many(c, items, 4) == -ENOSPC);
    m = stats(c);
    assert(m.checkpoints == 3 && m.unique_pages == 3 && !m.captures && !m.written_bytes);
    assert(!m.ram_bytes && cc_complete(c, 1) == 1);
    assert(cc_borrow_exact(c, ids + 1, 1, &data).bytes == 1 && !memcmp(data, "f", 1));
    uint8_t record[P];
    cc_result r = cc_export(c, ids + 1, 1, record, P);
    assert(r.tokens && cc_import(c, record, r.bytes));
    items[1].data = items[0].data;
    assert(!cc_put_many(c, items, 4));
    m = stats(c);
    assert(m.captures == 4 && m.shared_pages == 1 && m.unique_pages == 3 && m.written_bytes == 3);
    cc_put_item mix[] = {{{ids + 4, 1}, "k", 1}, items[0]};
    assert(!cc_put_many(c, mix, 2));
    assert(!cc_borrow_exact(c, ids + 1, 1, &data).tokens);
    assert(cc_borrow_exact(c, ids, 1, &data).bytes == 1 && !memcmp(data, "i", 1));
    assert(cc_borrow_exact(c, ids + 4, 1, &data).bytes == 1 && !memcmp(data, "k", 1));
    assert(stats(c).evictions == 2 && stats(c).written_bytes == 3);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
}

static void check_reopen(int dir) {
    cc_options room = opt;
    room.ram_bytes = 4 * P;
    uint8_t source[2 * P + 17] = {1}, out[sizeof source];
    source[P] = 2;
    source[2 * P] = 3;
    cc_cache *c = cc_create_paged(&room, domain);
    assert(c && cc_bind(c, dir, room.slots));
    assert(cc_put(c, a, 2, source, sizeof source) && !cc_status(c));
    assert(cc_put(c, b, 2, "kept", 4) && !cc_status(c));
    assert(!cc_destroy(c));

    int fd = openat(dir, "ctx.pages", O_RDWR);
    uint8_t last;
    assert(fd >= 0 && pread(fd, &last, 1, 2 * P) == 1 && last == 3);
    assert(pwrite(fd, "X", 1, 2 * P) == 1);
    c = cc_create_paged(&room, domain);
    assert(c && cc_bind(c, dir, room.slots));
    assert(cc_match(c, b, 2, out, 4).bytes == 4 && !memcmp(out, "kept", 4));
    memset(out, 0xa5, sizeof out);
    cc_result hit = cc_match(c, a, 3, out, sizeof out);
    assert(!hit.tokens && !hit.bytes && cc_tier(c) == CC_MISS);
    for (size_t i = 0; i < sizeof out; ++i) assert(out[i] == 0xa5);
    cc_metrics m = stats(c);
    assert(m.rejected == 1 && m.ram_bytes == P && m.read_bytes == sizeof source + 4);
    assert(cc_match(c, b, 2, out, 4).bytes == 4 && cc_tier(c) == CC_RAM);
    assert(!memcmp(out, "kept", 4));

    assert(pwrite(fd, &last, 1, 2 * P) == 1 && !close(fd));
    const void *view = NULL;
    hit = cc_borrow_exact(c, a, 2, &view);
    assert(hit.tokens == 2 && hit.bytes == sizeof source && cc_tier(c) == CC_FILE);
    assert(!memcmp(view, source, sizeof source));
    hit = cc_match(c, a, 3, out, sizeof out);
    assert(hit.tokens == 2 && hit.bytes == sizeof source && cc_tier(c) == CC_RAM);
    assert(!memcmp(out, source, sizeof source));
    m = stats(c);
    assert(m.ram_bytes == room.ram_bytes && m.read_bytes == 2 * sizeof source + 4);
    assert(m.file_hits == 2 && m.ram_hits == 2);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
}

int main(void) {
    char folder[] = "/tmp/paged-XXXXXX";
    assert(mkdtemp(folder));
    int dir = open(folder, O_RDONLY | O_DIRECTORY);
    assert(dir >= 0);
    check_reopen(dir);
    check_full_groups(dir);
    check_batch(dir);
    check_batch_reuse(dir);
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
