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
static int trigger, occurrence, terminate_child, armed;

long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f) {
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

static cc_cache *open_store(int dir) {
    cc_cache *cache = cc_create_paged(&options, domain);
    assert(cache && cc_bind(cache, dir, options.slots));
    return cache;
}

static void check(int dir, const char *expected) {
    cc_cache *cache = open_store(dir);
    const void *value;
    cc_result r = cc_borrow_exact(cache, id, 3, &value);
    assert(r.tokens == 3 && r.bytes == 5 && !memcmp(value, expected, 5));
    cc_metrics m;
    assert(!cc_metrics_read(cache, &m) && m.unique_pages == 1 && !m.rejected);
    /* Reuse after a crash must not depend on cleaning up orphaned files. */
    assert(cc_put(cache, id, 3, "again", 5) && !cc_status(cache));
    assert(!cc_destroy(cache));
    cache = open_store(dir);
    assert(cc_borrow_exact(cache, id, 3, &value).tokens == 3 && !memcmp(value, "again", 5));
    assert(!cc_destroy(cache));
}

static void exercise(int nr, int nth, int crash, int published) {
    char folder[] = "/tmp/ctx-crash-XXXXXX";
    assert(mkdtemp(folder));
    int dir = open(folder, O_RDONLY | O_DIRECTORY);
    cc_cache *c = open_store(dir);
    assert(cc_put(c, id, 3, "older", 5) && !cc_status(c) && !cc_destroy(c));
    int child = fork();
    assert(child >= 0);
    if (!child) {
        cc_cache *writer = open_store(dir);
        trigger = nr;
        occurrence = nth;
        terminate_child = crash;
        armed = 1;
        int ok = cc_put(writer, id, 3, "newer", 5);
        armed = 0;
        assert(!crash && ok == published && cc_status(writer) == -EIO);
        if (published) {
            /* Failure syncing the renamed directory freezes extent reuse. */
            assert(!cc_put(writer, id, 3, "third", 5) && cc_status(writer) == -EIO);
        }
        assert(!cc_destroy(writer));
        _exit(0);
    }
    int status;
    assert(waitpid(child, &status, 0) == child);
    if (crash) assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
    else assert(WIFEXITED(status) && !WEXITSTATUS(status));
    check(dir, published ? "newer" : "older");
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(folder));
}

int main(void) {
    for (int crash = 0; crash <= 1; ++crash) {
        exercise(__NR_pwrite64, 1, crash, 0);
        exercise(__NR_fdatasync, 1, crash, 0);
        exercise(__NR_pwrite64, 2, crash, 0);
        exercise(__NR_fsync, 1, crash, 0);
        exercise(__NR_renameat, 1, crash, crash);
        exercise(__NR_fsync, 2, crash, 1);
    }
    puts("publication: 6 process deaths, 6 I/O failures, old/new recovery and next commit OK");
}
