#include "internal.h"
#include "io.h"

/* Only the owner's thread mutates the index. The kernel or child writes
   into a separate buffer, never into a live or recyclable page. */
struct Pending {
    Entry *entry;
    uint8_t *data;
    size_t allocation, bytes;
    unsigned count, next, batch;
    int pid;
    int stale;
    Page *page[];
};

static void release_pending(Store *s) {
    Pending *job = s->pending;
    release(job->data, job->bytes);
    release(job, job->allocation);
    s->pending = NULL;
}

void pc_invalidate(Store *s) {
    if (s->pending) s->pending->stale = 1;
}

static int queue_batch(Store *s) {
    Pending *job = s->pending;
    pc_read items[PC_IO_DEPTH];
    unsigned n = job->count - job->next;
    if (n > PC_IO_DEPTH) n = PC_IO_DEPTH;
    for (unsigned i = 0; i < n; ++i) {
        unsigned j = job->next + i;
        Page *p = job->page[j];
        items[i] = (pc_read){job->data + j * s->options.page_bytes,
                             body(s, p) - s->arena, p->bytes};
    }
    int rc = pc_ring_post(s->ring, s->fd, items, n);
    if (rc) return rc;
    job->batch = n;
    s->stats.ring_reads += n;
    return 0;
}

/* The child only executes freestanding code against its inherited snapshot. */
static int start_worker(Store *s) {
    Pending *job = s->pending;
    int pid = os(__NR_fork, 0, 0, 0, 0, 0, 0);
    if (pid < 0) return pid;
    if (!pid) {
        int rc = 0;
        for (unsigned i = 0; i < job->count; ++i) {
            uint8_t *dst = job->data + i * s->options.page_bytes;
            if (pc_read_page(s, job->page[i], dst)) {
                rc = 1;
                break;
            }
        }
        os(__NR_exit, rc, 0, 0, 0, 0, 0);
        __builtin_unreachable();
    }
    job->pid = pid;
    s->stats.worker_reads += job->count;
    return 0;
}

static Entry *candidate(Store *s, const uint32_t *ids, uint64_t count) {
    if (s->fd < 0 || !ids || !count || count > CC_MAX_TOKENS) return NULL;
    Entry *e = pc_best(s, ids, count);
    Record *r = s->imported;
    if (e && r && e->count <= r->count && r->count <= count &&
        equal(r->ids, ids, r->count * 4)) return NULL;
    return e;
}

uint64_t pc_hint(Store *s, const uint32_t *ids, uint64_t count) {
    Entry *e = candidate(s, ids, count);
    if (!e) return 0;
    int issued = 0;
    uint64_t epoch = ++s->clock;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (p->resident || p->seen == epoch) continue;
        p->seen = epoch;
        if (!os(__NR_readahead, s->fd, body(s,p) - s->arena, p->bytes, 0, 0, 0)) issued = 1;
    }
    return issued;
}

static uint64_t submit(Store *s, const uint32_t *ids, uint64_t count, int exact) {
    if (s->pending) return 0;
    Entry *e = candidate(s, ids, count);
    uint64_t staged = s->imported ? s->imported->size : 0;
    if (!e || (exact && e->count != count) ||
        e->distinct * s->options.page_bytes + staged > s->stats.ram_limit) return 0;
    size_t allocation = sizeof(Pending) + e->pages * sizeof(Page *);
    Pending *job = reserve(allocation);
    if (!job) return 0;
    job->entry = e;
    job->allocation = allocation;
    uint64_t epoch = ++s->clock;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (!p->resident && p->seen != epoch) job->page[job->count++] = p;
        p->seen = epoch;
    }
    if (!job->count) {
        release(job, allocation);
        return 0;
    }
    job->bytes = s->options.page_bytes * job->count;
    long dst = os(__NR_mmap, 0, job->bytes, PROT_READ | PROT_WRITE,
                  MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (dst < 0) {
        release(job, allocation);
        return 0;
    }
    job->data = (uint8_t *)dst;
    s->pending = job;
    if (s->options.io != CC_IO_WORKER && !s->stats.ring_error) {
        if (!s->ring) s->stats.ring_error = pc_ring_open(&s->ring);
        if (s->ring) {
            int rc = queue_batch(s);
            if (!rc) return 1;
            s->stats.ring_error = rc;
        }
    }
    if (s->options.io != CC_IO_RING && !start_worker(s)) return 1;
    release_pending(s);
    return 0;
}

uint64_t pc_submit(Store *s, const uint32_t *ids, uint64_t count) {
    return submit(s, ids, count, 0);
}

PUBLIC uint64_t cc_submit_exact(cc_cache *cache, const uint32_t *ids, uint64_t count) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    return s ? submit(s, ids, count, 1) : 0;
}

static int finish_worker(Pending *job, int wait) {
    int status;
    long pid;
    do {
        pid = os(__NR_wait4, job->pid, (long)&status, wait ? 0 : 1, 0, 0, 0);
    } while (pid == -EINTR);
    if (!pid) return 0;
    return pid == job->pid && status == 0 ? 1 : -EIO;
}

static int finish_ring(Store *s, int wait) {
    Pending *job = s->pending;
    for (;;) {
        int rc = pc_ring_reap(s->ring, wait);
        if (rc <= 0) return rc;
        job->next += job->batch;
        if (job->stale || job->next == job->count) return 1;
        rc = queue_batch(s);
        if (rc) return rc;
        if (!wait) return 0;
    }
}

int64_t pc_complete(Store *s, uint64_t wait) {
    Pending *job = s->pending;
    if (!job) return 0;
    int rc = job->pid ? finish_worker(job, !!wait) : finish_ring(s, !!wait);
    if (!rc) return -EAGAIN;
    int64_t promoted = 0;
    if (job->stale) {
        ++s->stats.discarded;
        goto done;
    }
    if (rc < 0) goto failed;
    for (unsigned i = 0; i < job->count; ++i) {
        Page *p = job->page[i];
        uint8_t *ptr = job->data + i * s->options.page_bytes;
        s->stats.read_bytes += p->bytes;
        if (pc_hash(ptr, p->bytes) != p->hash) goto failed;
    }
    for (unsigned i = 0; i < job->count; ++i) {
        Page *p = job->page[i];
        copy(body(s, p), job->data + i * s->options.page_bytes, p->bytes);
        pc_touch(s, p);
    }
    Entry *e = job->entry;
    for (uint64_t i = 0; i < e->pages; ++i) pc_touch(s, e->part[i]);
    e->last = ++s->clock;
    promoted = e->count;
    goto done;
failed:
    ++s->stats.rejected;
done:
    release_pending(s);
    pc_trim(s);
    return promoted;
}

void pc_close_io(Store *s) {
    if (s->pending) {
        pc_invalidate(s);
        pc_complete(s, 1);
    }
    pc_ring_close(s->ring);
    s->ring = NULL;
}
