#ifndef CONTEXT_ASM_PAGED_H
#define CONTEXT_ASM_PAGED_H

#include "context.h"
#define CC_PAGED_ABI_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

/* Opt in with cc_create_paged; use the normal context.h calls thereafter.
   All capacities are bytes. Payload budgets exclude keys, metadata and
   transient engine/validation buffers. Zero storage bytes disables files. */
typedef struct {
    uint64_t slots;          /* 1..CC_MAX_SLOTS, including file-only entries */
    uint64_t record_limit;   /* same envelope limit as cc_create */
    uint64_t page_bytes;     /* power of two, 4096..1048576 */
    uint64_t ram_bytes;
    uint64_t storage_bytes;
    uint64_t io;
} cc_options;

enum { CC_IO_AUTO = 0, CC_IO_WORKER = 1, CC_IO_RING = 2 };
enum { CC_DEVICE = 3, CC_MIXED = 4 };

uint32_t cc_paged_abi_version(void);
cc_cache *cc_create_paged(const cc_options *, const uint8_t domain[CC_DOMAIN_BYTES]);

typedef struct {
    cc_span key;
    const void *data;
    uint64_t bytes;
} cc_put_item;

/* Publish 1..128 distinct keys together in a bound writable store.
   Keep keys and payloads valid and immutable until this call returns.
   Both the sum of record sizes and the page-rounded payloads must fit
   128 MiB. -ENOSPC means split the group. A negative errno publishes
   nothing. On zero, check cc_status for directory sync failure as for
   cc_put: the whole group is visible but durability may be uncertain. */
int64_t cc_put_many(cc_cache *, const cc_put_item *, uint64_t count);

/* As cc_submit, but only for an exact page-store key. Pair this with
   cc_borrow_exact when shorter prefixes cannot resume an engine. */
uint64_t cc_submit_exact(cc_cache *, const uint32_t *ids, uint64_t count);

typedef struct {
    uint64_t offset;
    uint64_t bytes;
    const void *data;
} cc_edit;

/* Create a new independent key from an exact base. Edits are ordered,
   non-overlapping and within the new length. Unwritten growth is zero.
   The old key may be the same as the new one. An attached store returns
   -EAGAIN if the base has a pending import: cc_flush it before forking.
   Return zero or a negative errno. */
int64_t cc_fork(cc_cache *, cc_span base, cc_span target, uint64_t bytes,
                const cc_edit *edits, uint64_t edit_count);

enum { CC_REGION_APPEND = 1, CC_REGION_REPLACE = 2 };
typedef struct {
    uint64_t op, parent_offset, parent_bytes;
    const void *data;
    uint64_t bytes;
} cc_region;

/* Partition the exact parent's payload into ordered, nonempty regions.
   APPEND retains the region and adds bytes at its end (zero to keep).
   REPLACE supplies the complete new region, which must be nonempty.
   The child key must strictly extend the parent. Keep all inputs immutable
   and independent of cache storage until return. A negative errno publishes
   nothing. On zero check cc_status for durability as for cc_put_many. */
int64_t cc_capture_regions(cc_cache *, cc_span parent, cc_span child,
                           const cc_region *regions, uint64_t count);

/* Optional, synchronous device mirror. The engine owns a contiguous buffer
   and callbacks. Return 0 only after all bytes are available at destination.
   Offsets and lengths never exceed capacity. Do not reenter the cache. */
typedef struct {
    void *user;
    int64_t (*upload)(void *user, uint64_t offset, const void *src, uint64_t bytes);
    int64_t (*download)(void *user, void *dst, uint64_t offset, uint64_t bytes);
    uint64_t capacity;
    uint64_t promote_after; /* distinct requests, at least one */
} cc_device;

/* Set NULL to forget the mirror before releasing the device buffer. */
int64_t cc_set_device(cc_cache *, const cc_device *);

/* Optional queued mirror, mutually exclusive with cc_device. The adapter
   owns depth pinned pages starting at staging, and capacity device bytes.
   start queues a copy on lane i using staging + i * page_bytes. On error
   nothing may still touch either buffer. fence returns -EAGAIN only for a
   pending poll; all other results (including errors) must retire the lane.
   Both callbacks return zero on success. No reentry. See docs/tiering.md. */
enum { CC_UPLOAD = 1, CC_DOWNLOAD = 2 };
typedef struct {
    void *user;
    void *staging;
    uint64_t page_bytes, capacity, depth, promote_after;
    int64_t (*start)(void *user, uint64_t lane, uint64_t op, uint64_t offset, uint64_t bytes);
    int64_t (*fence)(void *user, uint64_t lane, uint64_t wait);
} cc_async_device;

int64_t cc_set_async_device(cc_cache *, const cc_async_device *);
typedef uint64_t cc_ticket;
/* Exact key, zero-based page. On success, reap the ticket once, even after
   cancel. A download copies verified bytes to optional out at completion.
   Returns bytes, -EAGAIN on poll, or a terminal negative errno. */
int64_t cc_transfer_submit(cc_cache *, cc_span, uint64_t page, uint64_t op, cc_ticket *);
int64_t cc_transfer_cancel(cc_cache *, cc_ticket);
int64_t cc_transfer_complete(cc_cache *, cc_ticket, uint64_t wait, void *out, uint64_t capacity);
/* Reap automatic promotions and prefetches only. Returns remaining count. */
int64_t cc_tier_progress(cc_cache *, uint64_t wait);

/* Live payload limits, rounded down to pages. UINT64_MAX restores the
   corresponding configured ceiling. May evict committed checkpoints. */
int64_t cc_tier_limits(cc_cache *, uint64_t ram, uint64_t device, uint64_t storage);

/* Cost per distinct page and per input token, all in the same units. */
typedef struct {
    uint64_t ram, device, file, token;
} cc_tier_costs;
typedef struct {
    uint64_t ram_pages, device_pages, file_pages, restore, recompute;
} cc_tier_estimate;
enum { CC_RECOMPUTE = 0, CC_RESTORE = 1 };
int64_t cc_tier_set_costs(cc_cache *, const cc_tier_costs *); /* NULL resets */
int64_t cc_tier_plan(cc_cache *, cc_span, cc_tier_estimate *);

typedef struct {
    uint64_t tokens, restore, total, cold;
} cc_prefix_plan;

/* Price every matching saved cut up to limit (inclusive) divisible by
   alignment. Requires costs set. Total includes residual prefill; cold
   wins ties, then the longer cut. No payload I/O. On CC_RESTORE borrow
   exactly plan.tokens IDs and check the result before using it. */
int64_t cc_tier_plan_prefix(cc_cache *, cc_span prompt, uint64_t limit,
                            uint64_t alignment, cc_prefix_plan *);

enum { CC_PREFETCH_FILE = 1, CC_PREFETCH_HINT = 2, CC_PREFETCH_DEVICE = 3 };
int64_t cc_tier_prefetch(cc_cache *, cc_span);
int64_t cc_tier_borrow_exact(cc_cache *, cc_span, const void **payload, uint64_t *bytes);

typedef struct {
    uint64_t checkpoints, logical_bytes, references, unique_pages;
    uint64_t ram_bytes, storage_bytes, device_bytes;
    uint64_t ram_limit, storage_limit, device_limit;
    uint64_t requests, misses, ram_hits, file_hits, device_hits, mixed_hits;
    uint64_t reused_tokens, captures, forks, shared_pages, evictions;
    uint64_t read_bytes, written_bytes, uploads, downloads, rejected;
    uint64_t ring_reads, worker_reads, discarded;
    int64_t ring_error;
    uint64_t device_errors, device_evictions, uploaded_bytes, downloaded_bytes;
} cc_metrics;

/* Snapshot only. Does not invalidate a borrowed pointer. */
int64_t cc_metrics_read(cc_cache *, cc_metrics *);

/* A shared read-only directory lock lasts until cc_destroy. The reader
   opens existing files only, with zero retained RAM and no device. It
   checks the catalog at open and validates payloads lazily on lookup. */
typedef struct {
    cc_options options;
    uint8_t domain[CC_DOMAIN_BYTES];
    uint64_t generation, entries;
} cc_catalog;

int64_t cc_open_catalog(int dirfd, cc_catalog *info, cc_cache **reader);

/* Enumerate committed keys in catalog order, excluding staged imports.
   The span is borrowed; copy the IDs before modifying the store. */
int64_t cc_key_at(cc_cache *, uint64_t index, cc_span *key, uint64_t *bytes);

/* Exact committed payload length, zero for absent, negative errno for
   invalid input. Like cc_key_at this consults metadata only. */
int64_t cc_key_size(cc_cache *, cc_span key);

#ifdef __cplusplus
}
#endif
#endif
