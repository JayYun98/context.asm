#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { P = 4096, DEPTH = 2 };
typedef struct {
    unsigned op, offset, bytes;
    int ready;
} Lane;

typedef struct {
    unsigned char gpu[2 * P], host[DEPTH * P];
    Lane lanes[DEPTH];
    int fail_start, fail_finish, busy;
} Memory;

static int64_t start(void *user, uint64_t lane, uint64_t op, uint64_t off, uint64_t n) {
    Memory *m = user;
    assert(lane < DEPTH && !m->lanes[lane].op);
    assert(n && n <= P && off % P == 0 && off + n <= sizeof(m->gpu));
    for (unsigned i = 0; i < DEPTH; ++i)
        assert(!m->lanes[i].op || m->lanes[i].offset != off);
    if (m->fail_start) return -EIO;
    m->lanes[lane] = (Lane){op, off, n, 0};
    ++m->busy;
    return 0;
}

static int64_t fence(void *user, uint64_t lane, uint64_t wait) {
    Memory *m = user;
    Lane *l = m->lanes + lane;
    assert(l->op);
    if (!wait && !l->ready) return -EAGAIN;
    void *host = m->host + lane * P;
    void *gpu = m->gpu + l->offset;
    if (l->op == CC_UPLOAD) memcpy(gpu, host, l->bytes);
    else memcpy(host, gpu, l->bytes);
    l->op = 0;
    --m->busy;
    return m->fail_finish ? -EIO : 0;
}

static cc_metrics metrics(cc_cache *c) {
    cc_metrics m;
    assert(!cc_metrics_read(c, &m));
    assert(m.device_bytes <= m.device_limit && m.ram_bytes <= m.ram_limit &&
           m.storage_bytes <= m.storage_limit);
    return m;
}

static void check(cc_cache *c, cc_span key, const void *want, uint64_t n, unsigned tier) {
    const void *data;
    cc_result r = cc_borrow_exact(c, key.ids, key.count, &data);
    assert(r.tokens == key.count && r.bytes == n && cc_tier(c) == tier);
    assert(!memcmp(data, want, n));
    metrics(c);
}

static void transfers(cc_cache *c, Memory *m, cc_span key) {
    unsigned char value[P + 7], out[sizeof value];
    memset(value, 'A', P);
    memset(value + P, 'Z', 7);
    assert(cc_put(c, key.ids, 1, value, sizeof value));
    cc_ticket a, b, extra;
    assert(!cc_transfer_submit(c, key, 0, CC_UPLOAD, &a));
    assert(cc_transfer_submit(c, key, 0, CC_UPLOAD, &extra) == -EBUSY);
    assert(!cc_transfer_submit(c, key, 1, CC_UPLOAD, &b));
    assert(a && b && a != b && m->busy == 2);
    assert(cc_tier_limits(c, 0, P, UINT64_MAX) == -EBUSY);
    assert(cc_transfer_complete(c, a, 0, NULL, 0) == -EAGAIN);
    check(c, key, value, sizeof value, CC_FILE);
    m->lanes[1].ready = 1;
    assert(cc_transfer_complete(c, b, 0, NULL, 0) == 7);
    assert(cc_transfer_complete(c, b, 1, NULL, 0) == -ENOENT);
    assert(cc_transfer_complete(c, a, 1, NULL, 0) == P);
    assert(!cc_transfer_submit(c, key, 0, CC_DOWNLOAD, &a));
    assert(!cc_transfer_submit(c, key, 1, CC_DOWNLOAD, &b));
    assert(cc_transfer_complete(c, b, 1, out + P, 7) == 7);
    assert(cc_transfer_complete(c, a, 1, out, P) == P);
    assert(!memcmp(out, value, sizeof out));
    check(c, key, value, sizeof value, CC_DEVICE);

    m->gpu[0] ^= 1;
    memset(out, 0, sizeof out);
    assert(!cc_transfer_submit(c, key, 0, CC_DOWNLOAD, &a));
    assert(cc_transfer_complete(c, a, 1, out, P) == -EBADMSG && !out[0]);
    check(c, key, value, sizeof value, CC_MIXED);
    m->fail_start = 1;
    assert(cc_transfer_submit(c, key, 0, CC_UPLOAD, &a) == -EIO);
    m->fail_start = 0;
    m->fail_finish = 1;
    check(c, key, value, sizeof value, CC_FILE);
    assert(metrics(c).device_errors == 3 && !metrics(c).device_bytes);
    assert(!cc_transfer_submit(c, key, 0, CC_UPLOAD, &a));
    assert(cc_transfer_complete(c, a, 1, NULL, 0) == -EIO);
    m->fail_finish = 0;
    assert(!cc_transfer_submit(c, key, 0, CC_UPLOAD, &a));
    assert(!cc_transfer_cancel(c, a));
    assert(cc_transfer_complete(c, a, 0, NULL, 0) == -EAGAIN);
    assert(!cc_transfer_submit(c, key, 1, CC_UPLOAD, &b));
    assert(cc_put(c, key.ids, 1, "new", 3));
    assert(cc_transfer_submit(c, key, 0, CC_UPLOAD, &extra) == -EAGAIN);
    assert(cc_transfer_complete(c, a, 1, NULL, 0) == -ECANCELED);
    assert(!cc_transfer_submit(c, key, 0, CC_UPLOAD, &extra));
    assert(cc_transfer_complete(c, extra, 1, NULL, 0) == 3);
    assert(cc_transfer_complete(c, b, 1, NULL, 0) == -ESTALE);
    check(c, key, "new", 3, CC_DEVICE);
    assert(!cc_transfer_submit(c, key, 0, CC_DOWNLOAD, &a));
    assert(cc_put(c, key.ids, 1, "updated", 7));
    assert(cc_transfer_complete(c, a, 1, out, P) == -ESTALE && !out[0]);
    check(c, key, "updated", 7, CC_FILE);
}

static void policy(cc_cache *c, Memory *m, cc_span key, cc_span other) {
    cc_tier_costs costs = {1, 10, 100, 50};
    cc_tier_estimate plan;
    assert(!cc_tier_set_costs(c, &costs));
    const void *out;
    uint64_t bytes;
    uint64_t reads = metrics(c).read_bytes;
    assert(cc_tier_plan(c, key, &plan) == CC_RECOMPUTE);
    assert(plan.restore == 100 && plan.recompute == 50);
    assert(cc_tier_borrow_exact(c, key, &out, &bytes) == CC_RECOMPUTE && !out && !bytes);
    assert(!cc_tier_prefetch(c, key) && metrics(c).read_bytes == reads);
    costs.token = 101;
    assert(!cc_tier_set_costs(c, &costs));
    assert(cc_tier_borrow_exact(c, key, &out, &bytes) == CC_RESTORE);
    assert(bytes == 7 && !memcmp(out, "updated", bytes));
    assert(m->busy == 1 && cc_tier_progress(c, 0) == 1);
    m->lanes[0].ready = 1;
    assert(cc_tier_plan(c, key, &plan) == CC_RESTORE && plan.device_pages == 1);
    assert(!m->busy && plan.restore == costs.device);
    check(c, key, "updated", 7, CC_DEVICE);
    assert(!cc_tier_limits(c, P, P, UINT64_MAX));
    assert(cc_tier_prefetch(c, key) == CC_PREFETCH_DEVICE);
    assert(!cc_tier_progress(c, 1));
    check(c, key, "updated", 7, CC_RAM);
    assert(!cc_tier_limits(c, 0, P, UINT64_MAX));
    assert(cc_put(c, other.ids, 1, "cold", 4));
    check(c, other, "cold", 4, CC_FILE);
    check(c, key, "updated", 7, CC_DEVICE);
    assert(!cc_tier_limits(c, P, 0, UINT64_MAX));
    assert(metrics(c).device_evictions && !metrics(c).device_bytes);
    check(c, key, "updated", 7, CC_RAM);
    assert(cc_tier_prefetch(c, other) == CC_PREFETCH_FILE);
    assert(cc_complete(c, 1) == 1);
    check(c, other, "cold", 4, CC_RAM);
    assert(cc_tier_limits(c, P, 0, 0) == -ENOSPC);
    assert(!cc_tier_limits(c, P, 0, P));
    assert(metrics(c).storage_bytes == P && metrics(c).checkpoints == 1);
    assert(cc_tier_plan(c, key, &plan) == CC_RECOMPUTE);
    assert(cc_tier_plan(c, other, &plan) == CC_RESTORE);
}

static void shared_pages(const cc_async_device *api, const uint8_t *domain) {
    cc_options opts = {3, 3 * P, P, 2 * P, 0, CC_IO_AUTO};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && !cc_set_async_device(c, api));
    uint32_t a = 10, b = 11;
    cc_span key = {&a, 1}, forked = {&b, 1};
    unsigned char value[2 * P];
    memset(value, 8, sizeof value);
    assert(cc_put(c, &a, 1, value, sizeof value));
    assert(!cc_fork(c, key, forked, sizeof value, NULL, 0));
    cc_ticket first, second;
    assert(!cc_transfer_submit(c, key, 0, CC_UPLOAD, &first));
    assert(cc_transfer_submit(c, forked, 1, CC_UPLOAD, &second) == -EBUSY);
    assert(cc_put(c, &a, 1, "x", 1));
    assert(!cc_transfer_submit(c, forked, 1, CC_UPLOAD, &second));
    assert(cc_transfer_complete(c, first, 1, NULL, 0) == -ESTALE);
    assert(cc_transfer_complete(c, second, 1, NULL, 0) == P);
    cc_tier_estimate plan;
    assert(cc_tier_plan(c, forked, &plan) == CC_RESTORE && plan.device_pages == 1);
    check(c, forked, value, sizeof value, CC_DEVICE);
    assert(!cc_tier_limits(c, P, 0, 0));
    assert(metrics(c).checkpoints == 1);
    check(c, forked, value, sizeof value, CC_RAM);
    assert(!cc_destroy(c));
}

int main(void) {
    char folder[] = "/tmp/tiering-XXXXXX";
    assert(mkdtemp(folder));
    int dir = open(folder, O_DIRECTORY | O_RDONLY);
    Memory m = {0};
    cc_async_device api = {&m, m.host, P, sizeof m.gpu, DEPTH, 100, start, fence};
    cc_options opts = {4, 4*P, P, 2*P, 8*P, CC_IO_WORKER};
    uint8_t domain[32] = {1};
    shared_pages(&api, domain);
    uint32_t ids[] = {1, 2};
    cc_span key = {ids, 1}, other = {ids + 1, 1};
    cc_cache *c = cc_create_paged(&opts, domain);
    assert(c && dir >= 0 && cc_bind(c, dir, opts.slots));
    assert(!cc_set_async_device(c, &api));
    assert(!cc_tier_limits(c, 0, UINT64_MAX, UINT64_MAX));
    transfers(c, &m, key);
    api.promote_after = 1;
    assert(!cc_set_async_device(c, &api));
    policy(c, &m, key, other);
    assert(!cc_destroy(c));

    c = cc_create_paged(&opts, domain);
    assert(c && cc_bind(c, dir, opts.slots));
    assert(metrics(c).storage_limit == opts.storage_bytes && metrics(c).checkpoints == 1);
    check(c, other, "cold", 4, CC_FILE);
    assert(!cc_set_async_device(c, &api));
    cc_ticket ticket;
    assert(!cc_transfer_submit(c, other, 0, CC_UPLOAD, &ticket));
    assert(!cc_set_device(c, NULL) && !m.busy);
    assert(cc_transfer_complete(c, ticket, 1, NULL, 0) == -ENOENT);
    assert(!cc_set_async_device(c, &api));
    assert(!cc_transfer_submit(c, other, 0, CC_UPLOAD, &ticket));
    assert(!cc_destroy(c) && !m.busy);
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
    assert(!close(dir) && !rmdir(folder));
    puts("tiering: DMA fences, stale/cancel, fallback, pressure, costs, prefetch and restart OK");
}
