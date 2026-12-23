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

enum { P = 4096, W = P / 4 };
static const uint8_t domain[32] = {0x62};
static const uint32_t ids[] = {17, 41, 23, 53};
static const cc_span parent = {ids, 2}, child = {ids, 3};
static const cc_options opts = {2, 8 * P, P, 0, 8 * P, CC_IO_WORKER};

typedef struct {
    uint32_t k[4][W], v[4][W], ssm;
} State;

static void step(State *s, unsigned t) {
    uint32_t x = s->ssm * 31 + ids[t];
    for (unsigned i = 0; i < W; ++i) {
        for (unsigned j = 0; j < t; ++j)
            x = x * 33 + s->k[j][i] + 7 * s->v[j][i];
        s->k[t][i] = x + i;
        s->v[t][i] = x * 13 + ids[t];
    }
    s->ssm = x;
}

static uint64_t pack(uint8_t *out, const State *s, unsigned t) {
    memcpy(out, s->k, t * P);
    memcpy(out + t * P, s->v, t * P);
    memcpy(out + 2 * t * P, &s->ssm, 4);
    return 2 * t * P + 4;
}

static void resume(cc_cache *c, unsigned t, const State *cold) {
    const void *payload;
    cc_result r = cc_borrow_exact(c, ids, t, &payload);
    assert(r.tokens == t && r.bytes == 2 * t * P + 4);
    const uint8_t *p = payload;
    State restored = {0};
    memcpy(restored.k, p, t * P);
    memcpy(restored.v, p + t * P, t * P);
    memcpy(&restored.ssm, p + 2 * t * P, 4);
    for (; t < 4; ++t) step(&restored, t);
    assert(!memcmp(&restored, cold, sizeof restored));
}

static int capture(cc_cache *c, const State *s) {
    cc_region regions[] = {
        {CC_REGION_APPEND, 0, 2 * P, s->k[2], P},
        {CC_REGION_APPEND, 2 * P, 2 * P, s->v[2], P},
        {CC_REGION_REPLACE, 4 * P, 4, &s->ssm, 4},
    };
    return cc_capture_regions(c, parent, child, regions, 3);
}

static int fail_syscall = -1, die_after_rename;

long test_storage_syscall(long number, long a, long b, long c, long d, long e, long f) {
    if (number == fail_syscall) return -EIO;
    long rc = os(number, a, b, c, d, e, f);
    if (number == __NR_renameat && die_after_rename && !rc) kill(getpid(), SIGKILL);
    return rc;
}

static cc_cache *open_store(int dir) {
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && cc_bind(c, dir, opts.slots));
    return c;
}

static void repeated_page(cc_cache *c) {
    uint8_t buf[2 * P];
    memset(buf, 'A', sizeof buf);
    assert(cc_put(c, ids, 2, buf, P - 1));
    cc_region repeat = {CC_REGION_APPEND, 0, P - 1, buf, P + 1};
    assert(!cc_capture_regions(c, parent, child, &repeat, 1));
    cc_metrics m;
    assert(!cc_metrics_read(c, &m) && m.unique_pages == 2 && m.shared_pages == 1);
    const void *payload;
    assert(cc_borrow_exact(c, ids, 3, &payload).bytes == sizeof buf);
    assert(!memcmp(payload, buf, sizeof buf));
}

static void hybrid(void) {
    char path[] = "/tmp/ctx-regions-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_RDONLY | O_DIRECTORY);
    cc_cache *c = open_store(dir);
    State engine = {0};
    step(&engine, 0);
    step(&engine, 1);
    uint8_t buf[8 * P];
    uint64_t bytes = pack(buf, &engine, 2);
    assert(cc_put(c, ids, 2, buf, bytes) && !cc_status(c));
    step(&engine, 2);
    State cold = engine;
    step(&cold, 3);

    cc_region extend = {CC_REGION_APPEND, 0, bytes, "x", 1};
    fail_syscall = __NR_pread64;
    assert(cc_capture_regions(c, parent, child, &extend, 1) == -EIO);
    assert(!cc_key_size(c, child));
    fail_syscall = __NR_renameat;
    assert(capture(c, &engine) == -EIO && cc_status(c) == -EIO);
    fail_syscall = -1;
    assert(!cc_key_size(c, child));
    resume(c, 2, &cold);
    assert(!cc_destroy(c));

    int pid = fork();
    assert(pid >= 0);
    if (!pid) {
        c = open_store(dir);
        assert(!cc_key_size(c, child));
        die_after_rename = 1;
        capture(c, &engine);
        _exit(1);
    }
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
    cc_catalog info;
    assert(!cc_open_catalog(dir, &info, &c) && info.entries == 2 && info.generation == 2);
    assert(capture(c, &engine) == -EROFS);
    resume(c, 3, &cold);
    resume(c, 2, &cold);
    cc_result raw = cc_export(c, ids, 3, buf, sizeof buf);
    assert(raw.tokens == 3 && !memcmp(buf, "CTXASM01", 8));
    assert(!cc_destroy(c));
    cc_cache *legacy = cc_create(1, sizeof buf, domain);
    assert(legacy && cc_import(legacy, buf, raw.bytes));
    resume(legacy, 3, &cold);
    assert(!cc_destroy(legacy));

    cc_options staging = opts;
    staging.ram_bytes = sizeof buf;
    c = cc_create_paged(&staging, domain);
    assert(c && cc_bind(c, dir, staging.slots) && cc_import(c, buf, raw.bytes));
    assert(capture(c, &engine) == -EAGAIN);
    extend.parent_bytes = 6 * P + 4;
    assert(cc_capture_regions(c, child, (cc_span){ids, 4}, &extend, 1) == -EAGAIN);
    assert(!cc_destroy(c));

    c = open_store(dir);
    resume(c, 2, &cold);
    assert(!cc_tier_limits(c, 0, 0, 5 * P));
    assert(!cc_key_size(c, child) && cc_key_size(c, parent) > 0);
    assert(capture(c, &engine) == -ENOSPC);
    assert(!cc_tier_limits(c, 0, 0, 7 * P));
    cc_metrics before;
    assert(!cc_metrics_read(c, &before));
    assert(!capture(c, &engine) && !cc_status(c));
    cc_metrics m;
    assert(!cc_metrics_read(c, &m) && m.read_bytes == before.read_bytes);
    assert(m.written_bytes - before.written_bytes == 2 * P + 4);
    assert(!m.ram_bytes && m.unique_pages == 7 && m.forks == 1 && m.captures == 1);
    assert(!cc_key_size(c, parent));
    memset(&engine, 0, sizeof engine);
    assert(!cc_destroy(c));
    c = open_store(dir);
    resume(c, 3, &cold);
    repeated_page(c);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.pages", 0) && !unlinkat(dir, "ctx.index", 0));
    assert(!close(dir) && !rmdir(path));
}

static void boundaries(void) {
    cc_options o = opts;
    o.ram_bytes = 8 * P;
    o.storage_bytes = 0;
    cc_cache *c = cc_create_paged(&o, domain);
    uint8_t base[2 * P + 4], expected[sizeof base + 4];
    for (unsigned i = 0; i < sizeof base; ++i) base[i] = i * 7;
    assert(c && cc_put(c, ids, 2, base, sizeof base));
    cc_region r[] = {
        {CC_REGION_APPEND, 0, P - 1, "kv!", 3},
        {CC_REGION_APPEND, P - 1, P, NULL, 0},
        {CC_REGION_REPLACE, 2 * P - 1, 4, "state", 5},
        {CC_REGION_APPEND, 2 * P + 3, 1, NULL, 0},
    };
    assert(cc_capture_regions(c, parent, parent, r, 4) == -EINVAL);
    assert(cc_capture_regions(c, parent, (cc_span){ids + 1, 3}, r, 4) == -EINVAL);
    assert(cc_capture_regions(c, child, (cc_span){ids, 4}, r, 4) == -ENOENT);
    assert(cc_capture_regions(c, parent, child, r, UINT64_MAX) == -EINVAL);
    assert(cc_capture_regions(c, parent, child, r, 3) == -EINVAL);
    cc_region invalid[] = {
        {CC_REGION_APPEND, P, P, NULL, 0},
        {CC_REGION_APPEND, P - 2, P, NULL, 0},
        {CC_REGION_APPEND, P - 1, UINT64_MAX, NULL, 0},
        {CC_REGION_APPEND, P - 1, P, "x", UINT64_MAX},
        {CC_REGION_APPEND, P - 1, P, "x", 6 * P},
        {CC_REGION_REPLACE, P - 1, P, NULL, 1},
        {CC_REGION_REPLACE, P - 1, P, NULL, 0},
        {0, P - 1, P, "x", 1},
    };
    cc_region saved = r[1];
    for (unsigned i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        r[1] = invalid[i];
        assert(cc_capture_regions(c, parent, child, r, 4) == -EINVAL);
    }
    assert(!cc_key_size(c, child));
    r[1] = saved;
    assert(!cc_capture_regions(c, parent, child, r, 4));
    memcpy(expected, base, P - 1);
    memcpy(expected + P - 1, "kv!", 3);
    memcpy(expected + P + 2, base + P - 1, P);
    memcpy(expected + 2 * P + 2, "state", 5);
    expected[2 * P + 7] = base[2 * P + 3];
    const void *payload;
    assert(cc_borrow_exact(c, ids, 3, &payload).bytes == sizeof expected);
    assert(!memcmp(payload, expected, sizeof expected));
    assert(cc_borrow_exact(c, ids, 2, &payload).bytes == sizeof base);
    assert(!memcmp(payload, base, sizeof base));
    assert(!cc_destroy(c));
}

int main(void) {
    boundaries();
    hybrid();
    puts("regions: boundaries, KV and SSM resume, v1 export, eviction and recovery OK");
}
