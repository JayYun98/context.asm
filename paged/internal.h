#ifndef CC_PAGED_INTERNAL_H
#define CC_PAGED_INTERNAL_H

#include "paged.h"
#include "platform.h"

typedef struct Store Store;
typedef struct Page Page;
typedef struct Entry Entry;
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
    Record *(*lookup)(Store *, const uint32_t *, uint64_t);
    uint64_t (*bind)(Store *, uint64_t, uint64_t);
    int64_t (*flush)(Store *, const uint32_t *, uint64_t);
    uint64_t (*submit)(Store *, const uint32_t *, uint64_t);
    int64_t (*complete)(Store *, uint64_t);
    uint64_t (*prefetch)(Store *, const uint32_t *, uint64_t);
} Methods;

void cc_backend_attach(cc_cache *, Store *);
Store *cc_backend_get(cc_cache *);
uint64_t cc_backend_digest(const Record *);

struct Page {
    Page *next;
    uint64_t hash, seen;
    uint32_t bytes, refs;
};

struct Entry {
    uint64_t last, count, bytes, pages, distinct;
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
    Page **index, *pages, *free;
    uint64_t buckets, capacity, high;
    uint8_t *arena;
};

_Static_assert(offsetof(Store, options) == 32, "NASM backend header");
_Static_assert(sizeof(Methods) == 64, "NASM backend methods");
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

#endif
