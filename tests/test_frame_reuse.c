#include "paged.h"
#include "paged/platform.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { P = 16384, PAGES = 32, N = PAGES * P - 128, SLOTS = 8, SAVES = 28 };
static uint8_t data[N];
static int pages_fd = -1, fail_write;
static struct {
    int writes, catalogs, data_syncs, syncs, punches, discards;
    long bytes, reclaimed, discarded;
} io;

long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f) {
    if (number == __NR_pwrite64 && a == pages_fd && fail_write) return -EIO;
    long rc = os(number, a, b, c, d, e, f);
    if (number == __NR_openat && !strcmp((const char *)b, "ctx.pages")) pages_fd = rc;
    if (number == __NR_pwrite64 && rc > 0) {
        if (a == pages_fd) {
            ++io.writes;
            io.bytes += rc;
        } else ++io.catalogs;
    }
    if (number == __NR_fallocate) {
        ++io.punches;
        io.reclaimed += d;
    }
    if (number == __NR_madvise && c == MADV_DONTNEED) {
        ++io.discards;
        io.discarded += b;
    }
    io.data_syncs += number == __NR_fdatasync;
    io.syncs += number == __NR_fsync;
    return rc;
}

static void fill(uint32_t id) {
    for (unsigned i = 0; i < PAGES; ++i) {
        data[i * P] = id;
        data[i * P + 1] = i;
    }
}

static void expect(cc_cache *c, uint32_t id) {
    const void *value;
    fill(id);
    cc_result r = cc_borrow_exact(c, &id, 1, &value);
    assert(r.tokens == 1 && r.bytes == N && !memcmp(value, data, N));
}

static void churn(int dir) {
    const cc_options opts = {SLOTS, N + 128, P, SLOTS * PAGES * P, SLOTS * PAGES * P, CC_IO_AUTO};
    cc_cache *c = cc_create_paged(&opts, (uint8_t[32]){1});
    assert(c && cc_bind(c, dir, SLOTS));
    for (uint32_t id = 1; id <= SAVES; ++id) {
        fill(id);
        assert(cc_put(c, &id, 1, data, N) && !cc_status(c));
    }
    cc_metrics m;
    assert(!cc_metrics_read(c, &m) && m.captures == SAVES && m.evictions == SAVES - SLOTS);
    assert(m.written_bytes == SAVES * N && io.bytes == SAVES * N);
    assert(m.unique_pages == SLOTS * PAGES && m.ram_bytes == opts.ram_bytes);
    int discards = io.discards;
    long discarded = io.discarded;
    assert(!cc_destroy(c));

    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.generation == SAVES && info.entries == SLOTS);
    for (uint32_t id = SAVES - SLOTS + 1; id <= SAVES; ++id) expect(c, id);
    assert(!cc_destroy(c));
    printf("frame reuse: %d saves, %d data pwrite (%ld bytes), %d catalog pwrite, "
           "%d fdatasync, %d fsync, %d reclaim, %d discard, %d reopened OK\n",
           SAVES, io.writes, io.bytes, io.catalogs, io.data_syncs, io.syncs,
           io.punches, discards, SLOTS);
    fflush(stdout);
    assert(io.catalogs == SAVES && io.data_syncs == SAVES && io.syncs == 2 * SAVES);
    assert(io.writes == SAVES && io.punches == SAVES - SLOTS);
    assert(io.reclaimed == (SAVES - SLOTS) * PAGES * P);
    assert(discards == SAVES - SLOTS && discarded == (SAVES - SLOTS) * PAGES * P);
}

static void mixed_batch(int dir) {
    const cc_options opts = {2, 2 * P, P, 0, 4 * P, CC_IO_AUTO};
    cc_cache *c = cc_create_paged(&opts, (uint8_t[32]){2});
    assert(c && cc_bind(c, dir, 2));
    uint32_t ids[] = {1, 2};
    uint8_t a[P + 1] = {1, [P] = 2}, b[P + 1] = {1, [P] = 3};
    cc_put_item items[] = {{{ids, 1}, a, sizeof a}, {{ids + 1, 1}, b, sizeof b}};
    assert(!cc_put_many(c, items, 2));
    cc_metrics m;
    assert(!cc_metrics_read(c, &m) && m.unique_pages == 3 && m.shared_pages == 1);
    for (unsigned i = 4; i <= 12; i += 4) {
        a[0] = i;
        a[P] = i + 1;
        b[0] = i + 2;
        b[P] = i + 3;
        int punches = io.punches;
        fail_write = 1;
        assert(cc_put_many(c, items, 2) == -EIO && io.punches == punches);
        fail_write = 0;
        assert(!cc_put_many(c, items, 2) && !cc_status(c));
        assert(!cc_metrics_read(c, &m) && m.unique_pages == 4 && !m.ram_bytes);
    }
    assert(!cc_destroy(c));
    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.generation == 4);
    for (int i = 0; i < 2; ++i) {
        const void *value;
        assert(cc_borrow_exact(c, ids + i, 1, &value).bytes == sizeof a);
        assert(!memcmp(value, items[i].data, sizeof a));
    }
    assert(!cc_destroy(c));
}

int main(void) {
    char path[] = "build/frame-reuse-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_RDONLY | O_DIRECTORY);
    assert(dir >= 0);
    churn(dir);
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    mixed_batch(dir);
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(path));
    return 0;
}
