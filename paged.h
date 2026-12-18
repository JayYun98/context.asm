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

#ifdef __cplusplus
}
#endif
#endif
