#include "paged.h"
#include "paged/platform.h"
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { P = 4096, N = 4 * P + 37 };
static const uint32_t id = 42;
static struct {
    int writes, data_syncs, renames, fail;
    long first;
} io;

long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f) {
    if (number == __NR_pwrite64) {
        if (++io.writes == 1) io.first = c;
        if (io.fail) {
            if (io.writes == 1) return -EINTR;
            if (io.writes == 2) {
                assert(c == N);
                c = P + 7;
            } else {
                assert(c == N - P - 7);
                return -EIO;
            }
        }
    }
    io.data_syncs += number == __NR_fdatasync;
    io.renames += number == __NR_renameat;
    return os(number, a, b, c, d, e, f);
}

static void expect(cc_cache *c, const uint8_t *want) {
    const void *data;
    cc_result r = cc_borrow_exact(c, &id, 1, &data);
    assert(r.tokens == 1 && r.bytes == N && !memcmp(data, want, N));
}

static void exercise(int staged) {
    char path[] = "build/write-runs-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_RDONLY | O_DIRECTORY);
    cc_options opts = {1, N + 128, P, staged ? 0 : 5 * P, 5 * P, CC_IO_AUTO};
    cc_cache *c = cc_create_paged(&opts, (uint8_t[32]){1});
    assert(dir >= 0 && c && cc_bind(c, dir, 1));
    uint8_t data[N] = {1, [P] = 2, [2 * P] = 1, [3 * P] = 3, [4 * P] = 4};
    cc_put_item item = {{&id, 1}, data, N};
    memset(&io, 0, sizeof io);
    assert(!cc_put_many(c, &item, 1) && !cc_status(c));
    assert(io.writes == (staged ? 2 : 1) + 1 && io.data_syncs == 1 && io.renames == 1);
    assert(io.first == (staged ? 2 * P : N - P));
    cc_metrics m;
    assert(!cc_metrics_read(c, &m) && m.written_bytes == N - P && m.unique_pages == 4);

    memset(&io, 0, sizeof io);
    assert(!cc_put_many(c, &item, 1) && !cc_status(c));
    assert(io.writes == 1 && !io.data_syncs && io.renames == 1);

    uint8_t replacement[N] = {5, [P] = 6, [2 * P] = 7, [3 * P] = 8, [4 * P] = 9};
    item.data = replacement;
    memset(&io, 0, sizeof io);
    io.fail = 1;
    assert(cc_put_many(c, &item, 1) == -EIO && cc_status(c) == -EIO);
    assert(io.writes == 3 && !io.data_syncs && !io.renames);
    assert(!cc_metrics_read(c, &m) && m.written_bytes == N && m.captures == 2);
    assert(m.unique_pages == 4 && m.storage_bytes == 4 * P && !m.rejected);
    expect(c, data);
    assert(!cc_destroy(c));

    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.generation == 2);
    expect(c, data);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(path));
}

int main(void) {
    exercise(0);
    exercise(1);
    puts("write runs: arena, staged, duplicates and partial failure OK");
}
