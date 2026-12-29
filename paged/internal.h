#ifndef CC_PAGED_INTERNAL_H
#define CC_PAGED_INTERNAL_H

#include "paged.h"
#include "platform.h"
#include "io.h"

typedef struct Store Store;
typedef struct Page Page;
typedef struct Entry Entry;
typedef struct Pending Pending;
typedef struct Device Device;
typedef struct Transfer Transfer;
typedef struct __attribute__((packed, may_alias)) {
    uint8_t magic[8];
    uint64_t size, count, bytes;
    uint8_t domain[CC_DOMAIN_BYTES];
    uint64_t digest, reserved;
    uint32_t ids[];
} Record;

/* Private link with src/context.asm. All outward calls still go through
   the public cache handle. Only the core produces portable envelopes. */
typedef struct {
    void (*close)(Store *);
    uint64_t (*save)(Store *, const Record *, int persist);
    Record *(*lookup)(Store *, const uint32_t *, uint64_t, unsigned, const void **);
    uint64_t (*bind)(Store *, uint64_t, uint64_t);
    int64_t (*flush)(Store *, const uint32_t *, uint64_t);
    uint64_t (*submit)(Store *, const uint32_t *, uint64_t);
    int64_t (*complete)(Store *, uint64_t);
    uint64_t (*prefetch)(Store *, const uint32_t *, uint64_t);
    uint64_t (*put)(Store *, const void *, uint64_t, const void *, uint64_t);
    cc_result (*match)(Store *, const uint32_t *, uint64_t, void *, uint64_t);
} Methods;

void cc_backend_attach(cc_cache *, Store *);
Store *cc_backend_get(cc_cache *);
uint64_t cc_backend_digest(const Record *);

struct Page {
    Page *next;
    Page *older, *newer;
    const uint8_t *staged; /* borrowed until commit or rollback in a file-only store */
    uint64_t hash, seen;
    uint32_t bytes, refs;
    union { uint32_t projected; uint32_t read_index; }; /* exclusive plan/lookup scratch */
    unsigned resident, stored;
    Page *cooler, *hotter;
    uint32_t device_slot, hits;
    Transfer *transfer;
};

struct Entry {
    union { uint64_t last; Entry *next_free; };
    uint64_t count, bytes, pages, distinct;
    Page *part[]; /* followed by the token IDs */
};

struct Store {
    const Methods *ops;
    Record *scratch;
    int64_t *status;
    uint64_t *tier;

    cc_options options;
    cc_metrics stats;
    uint8_t domain[CC_DOMAIN_BYTES];
    uint64_t clock;
    Entry **entries;
    Entry *free_entries;
    Page **index, *pages, *free;
    uint64_t buckets, capacity, high;
    uint64_t legacy_extents, file_extents;
    Page *spare;
    uint8_t *arena;
    Page *oldest, *newest;
    Record *imported;
    int dir, fd, fault, readonly;
    uint64_t generation;
    Pending *pending;
    pc_ring *ring;
    Device *device;
    uint64_t ram_ceiling, storage_ceiling, next_ticket;
    cc_tier_costs costs;
};

_Static_assert(offsetof(Store, options) == 32, "NASM backend header");
_Static_assert(sizeof(Methods) == 80, "NASM backend methods");
_Static_assert(sizeof(Record) == CC_HEADER_BYTES, "v1 record header");

static inline uint32_t *tokens(Entry *e) {
    return (uint32_t *)(e->part + e->pages);
}

static inline size_t footprint(uint64_t count, uint64_t pages) {
    return sizeof(Entry) + pages * sizeof(Page *) + count * sizeof(uint32_t);
}

static inline uint8_t *body(Store *s, Page *p) {
    return s->arena + (p - s->pages) * s->options.page_bytes;
}

static inline uint64_t pages_for(Store *s, uint64_t n) {
    return (n + s->options.page_bytes - 1) / s->options.page_bytes;
}

#define PUBLIC __attribute__((visibility("default")))

uint64_t pc_hash(const void *, size_t);
Entry *pc_best(Store *, const void *, uint64_t);
void pc_invalidate(Store *);
void pc_close_io(Store *);
uint64_t pc_hint(Store *, const uint32_t *, uint64_t);
uint64_t pc_submit(Store *, const uint32_t *, uint64_t);
int64_t pc_complete(Store *, uint64_t);
Entry *pc_entry(Store *, const void *, uint64_t, uint64_t);
void pc_drop(Store *, Entry *);
void pc_install(Store *, unsigned, Entry *);
int pc_reference(Store *, Entry *, uint64_t, uint64_t, uint64_t);
void pc_clear(Store *);
void pc_touch(Store *, Page *);
void pc_trim(Store *);
int pc_rebudget(Store *, uint64_t ram, uint64_t storage);
int pc_load(Store *, Page *);
int pc_read_page(Store *, Page *, void *);
int pc_read_run(Store *, Page *, uint64_t, uint8_t *);
int pc_commit(Store *, Entry **plan, Entry **incoming, unsigned count);
uint64_t pc_bind(Store *, uint64_t, uint64_t);
void pc_detach(Store *);
void pc_reclaim(Store *, Page *, uint64_t);
void pc_forget_device(Store *, Page *);
void pc_close_device(Store *);
void pc_stale_entry(Store *, Entry *);
void pc_drain(Store *);
int pc_device_read(Store *, Page *, void *dst);
void pc_promote(Store *, Entry *, const uint8_t *state);

#endif
