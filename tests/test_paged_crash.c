#include "paged.h"
#include "paged/platform.h"
#include <assert.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

enum { P = 4096 };
static const uint32_t id[] = {501, 502, 503};
static const uint8_t domain[32] = {0xA1};
static const cc_options options = {1, 8192, P, 0, P, CC_IO_AUTO};
static const cc_options pair_options = {2, P, P, 0, 2 * P, CC_IO_AUTO};
static int trigger, occurrence, terminate_child, armed;
static int data_syncs, syncs, renames;

long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f) {
    if (armed) {
        data_syncs += number == __NR_fdatasync;
        syncs += number == __NR_fsync;
        renames += number == __NR_renameat;
    }
    int fire = armed && number == trigger && --occurrence == 0;
    if (fire && !terminate_child) return -EIO;
    long rc = os(number, a, b, c, d, e, f);
    if (fire) {
        assert(rc >= 0);
        kill(getpid(), SIGKILL); /* no destructor, no cooperative cleanup */
        _exit(3);
    }
    return rc;
}

static cc_cache *open_store(int dir, int batch) {
    const cc_options *opts = batch ? &pair_options : &options;
    cc_cache *cache = cc_create_paged(opts, domain);
    assert(cache && cc_bind(cache, dir, opts->slots));
    return cache;
}

static int put_pair(cc_cache *c, const char *first, const char *second) {
    cc_put_item pair[] = {{{id, 3}, first, 5}, {{id, 2}, second, 5}};
    return cc_put_many(c, pair, 2);
}

static void expect(cc_cache *cache, int batch, const char *first, const char *second) {
    const void *value;
    cc_result r = cc_borrow_exact(cache, id, 3, &value);
    assert(r.tokens == 3 && r.bytes == 5 && !memcmp(value, first, 5));
    if (batch) {
        r = cc_borrow_exact(cache, id, 2, &value);
        assert(r.tokens == 2 && r.bytes == 5 && !memcmp(value, second, 5));
    }
    cc_metrics m;
    assert(!cc_metrics_read(cache, &m) && m.unique_pages == (batch ? 2u : 1u) && !m.rejected);
}

static void check(int dir, int batch, int published) {
    cc_cache *cache = open_store(dir, batch);
    expect(cache, batch, published ? "newer" : "older", published ? "fresh" : "stale");
    /* Reuse after a crash must not depend on cleaning up orphaned files. */
    if (batch) {
        data_syncs = syncs = renames = 0;
        armed = 1;
        assert(!put_pair(cache, "again", "retry") && !cc_status(cache));
        armed = 0;
        assert(data_syncs == 1 && syncs == 2 && renames == 1);
    } else assert(cc_put(cache, id, 3, "again", 5) && !cc_status(cache));
    assert(!cc_destroy(cache));
    cache = open_store(dir, batch);
    expect(cache, batch, "again", "retry");
    assert(!cc_destroy(cache));
}

static void exercise(int nr, int nth, int crash, int published, int batch) {
    char folder[] = "/tmp/ctx-crash-XXXXXX";
    assert(mkdtemp(folder));
    int dir = open(folder, O_RDONLY | O_DIRECTORY);
    cc_cache *c = open_store(dir, batch);
    if (batch) assert(!put_pair(c, "older", "stale"));
    else assert(cc_put(c, id, 3, "older", 5));
    assert(!cc_status(c) && !cc_destroy(c));
    int child = fork();
    assert(child >= 0);
    if (!child) {
        cc_cache *writer = open_store(dir, batch);
        trigger = nr;
        occurrence = nth;
        terminate_child = crash;
        armed = 1;
        int ok;
        if (batch) {
            int rc = put_pair(writer, "newer", "fresh");
            assert(rc == (published ? 0 : -EIO));
            ok = !rc;
        } else ok = cc_put(writer, id, 3, "newer", 5);
        armed = 0;
        assert(!crash && ok == published && cc_status(writer) == -EIO);
        if (published) {
            /* Failure syncing the renamed directory freezes extent reuse. */
            assert(!cc_put(writer, id, 3, "third", 5) && cc_status(writer) == -EIO);
            if (batch) assert(put_pair(writer, "third", "other") == -EIO);
        }
        expect(writer, batch, published ? "newer" : "older", published ? "fresh" : "stale");
        assert(!cc_destroy(writer));
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    if (crash) assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
    else assert(WIFEXITED(status) && !WEXITSTATUS(status));
    check(dir, batch, published);
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(folder));
}

int main(void) {
    for (int crash = 0; crash <= 1; ++crash) {
        for (int batch = 0; batch <= 1; ++batch) {
            exercise(__NR_pwrite64, 1, crash, 0, batch);
            if (batch) exercise(__NR_pwrite64, 2, crash, 0, batch);
            exercise(__NR_fdatasync, 1, crash, 0, batch);
            exercise(__NR_pwrite64, 2 + batch, crash, 0, batch);
            exercise(__NR_fsync, 1, crash, 0, batch);
            exercise(__NR_renameat, 1, crash, crash, batch);
            exercise(__NR_fsync, 2, crash, 1, batch);
        }
    }
    puts("publication: single and batch, 13 process deaths, 13 I/O failures, old/new recovery OK");
}
