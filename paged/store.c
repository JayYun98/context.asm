#include "internal.h"

uint64_t pc_hash(const void *, size_t);

static unsigned bucket(Store *s, uint64_t hash) {
    return hash & (s->buckets - 1);
}

static Page *intern(Store *s, const void *data, uint32_t bytes) {
    uint64_t hash = pc_hash(data, bytes);
    Page **chain = s->index + bucket(s, hash);
    for (Page *p = *chain; p; p = p->next) {
        if (p->hash == hash && p->bytes == bytes && equal(body(s, p), data, bytes)) {
            ++p->refs;
            return p;
        }
    }
    Page *p = s->free;
    if (p) s->free = p->next;
    else {
        if (s->high == s->capacity) return NULL;
        p = s->pages + s->high++;
    }
    *p = (Page){.refs = 1, .bytes = bytes, .hash = hash, .next = *chain};
    *chain = p;
    copy(body(s, p), data, bytes);
    ++s->stats.unique_pages;
    s->stats.ram_bytes += s->options.page_bytes;
    return p;
}

static void drop_page(Store *s, Page *p) {
    if (--p->refs) return;
    Page **chain = s->index + bucket(s, p->hash);
    while (*chain != p) chain = &(*chain)->next;
    *chain = p->next;
    p->next = s->free;
    s->free = p;
    --s->stats.unique_pages;
    s->stats.ram_bytes -= s->options.page_bytes;
    os(__NR_madvise, (long)body(s, p), s->options.page_bytes, MADV_DONTNEED, 0, 0, 0);
}

static void discard(Store *s, Entry *e) {
    if (!e) return;
    for (uint64_t i = 0; i < e->pages; ++i)
        if (e->part[i]) drop_page(s, e->part[i]);
    release(e, footprint(e->count, e->pages));
}

static void remove_entry(Store *s, unsigned slot) {
    Entry *e = s->entries[slot];
    if (!e) return;
    s->stats.references -= e->pages;
    s->stats.logical_bytes -= e->bytes;
    --s->stats.checkpoints;
    s->entries[slot] = NULL;
    discard(s, e);
}

static int same(Entry *e, const void *ids, uint64_t count) {
    return e && e->count == count && equal(tokens(e), ids, 4 * count);
}

static unsigned destination(Store *s, const void *ids, uint64_t count) {
    unsigned victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = s->entries[i];
        if (same(e, ids, count)) return i;
        if (!e || e->last < oldest) {
            victim = i;
            oldest = e ? e->last : 0;
        }
    }
    return victim;
}

static Entry *best(Store *s, const void *ids, uint64_t count) {
    Entry *match = NULL;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = s->entries[i];
        if (e && e->count <= count && (!match || e->count > match->count) &&
            equal(tokens(e), ids, 4 * e->count)) match = e;
    }
    return match;
}

static Entry *begin_entry(Store *s, const void *ids, uint64_t count, uint64_t bytes) {
    uint64_t n = pages_for(s, bytes);
    Entry *e = reserve(footprint(count, n));
    if (!e) return NULL;
    e->last = ++s->clock;
    e->count = count;
    e->bytes = bytes;
    e->pages = n;
    copy(tokens(e), ids, 4 * count);
    return e;
}

static void append(Entry *e, uint64_t i, Page *p) {
    e->part[i] = p;
    if (p->seen != e->last) {
        p->seen = e->last;
        ++e->distinct;
    }
}

static int publish(Store *s, Entry *e) {
    if (e->distinct * s->options.page_bytes > s->stats.ram_limit) {
        discard(s, e);
        return -ENOSPC;
    }
    unsigned slot = destination(s, tokens(e), e->count);
    if (s->entries[slot] && !same(s->entries[slot], tokens(e), e->count))
        ++s->stats.evictions;
    remove_entry(s, slot);
    while (s->stats.ram_bytes > s->stats.ram_limit) {
        unsigned victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (unsigned i = 0; i < s->options.slots; ++i) {
            Entry *old = s->entries[i];
            if (old && old->last < oldest) {
                oldest = old->last;
                victim = i;
            }
        }
        ++s->stats.evictions;
        remove_entry(s, victim);
    }
    s->entries[slot] = e;
    s->stats.logical_bytes += e->bytes;
    s->stats.references += e->pages;
    ++s->stats.checkpoints;
    ++s->stats.captures;
    *s->status = 0;
    return 0;
}

static uint64_t save(Store *s, const Record *record, int persist) {
    (void)persist;
    const uint8_t *ids = (const uint8_t *)record + sizeof(*record);
    const uint8_t *ptr = ids + 4 * record->count;
    Entry *e = begin_entry(s, ids, record->count, record->bytes);
    if (!e) return 0;
    uint64_t left = record->bytes;
    for (uint64_t i = 0; i < e->pages; ++i) {
        uint64_t bytes = left < s->options.page_bytes ? left : s->options.page_bytes;
        Page *p = intern(s, ptr, bytes);
        if (!p) {
            discard(s, e);
            return 0;
        }
        append(e, i, p);
        ptr += bytes;
        left -= bytes;
    }
    return !publish(s, e);
}

static int edits_valid(const cc_edit *edits, uint64_t count, uint64_t bytes) {
    if (count > bytes || (count && !edits)) return 0;
    uint64_t end = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const cc_edit *r = &edits[i];
        if (!r->data || !r->bytes || r->offset < end || r->offset >= bytes ||
            r->bytes > bytes - r->offset) return 0;
        end = r->offset + r->bytes;
    }
    return 1;
}

static Page *edited_page(Store *s, Page *p, uint64_t start, uint64_t bytes,
                         const cc_edit *edits, uint64_t count, uint64_t *cursor) {
    uint64_t end = start + bytes;
    if (p && p->bytes == bytes && (*cursor == count || edits[*cursor].offset >= end)) {
        ++p->refs;
        return p;
    }
    uint8_t *dst = (uint8_t *)s->scratch;
    uint64_t keep = p ? (p->bytes < bytes ? p->bytes : bytes) : 0;
    if (keep) copy(dst, body(s, p), keep);
    for (uint64_t i = keep; i < bytes; ++i) dst[i] = 0;
    while (*cursor < count && edits[*cursor].offset < end) {
        const cc_edit *r = &edits[*cursor];
        uint64_t lo = r->offset > start ? r->offset : start;
        uint64_t hi = r->offset + r->bytes;
        if (hi > end) hi = end;
        copy(dst + (lo - start), (const uint8_t *)r->data + (lo - r->offset), hi - lo);
        if (hi < r->offset + r->bytes) break;
        ++*cursor;
    }
    return intern(s, dst, bytes);
}

PUBLIC int64_t cc_fork(cc_cache *cache, cc_span base, cc_span target, uint64_t bytes,
                       const cc_edit *edits, uint64_t count) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !base.ids || !target.ids || !base.count || base.count > CC_MAX_TOKENS ||
        !target.count || target.count > CC_MAX_TOKENS || !bytes ||
        bytes > s->options.record_limit ||
        sizeof(Record) + 4 * target.count + bytes > s->options.record_limit ||
        !edits_valid(edits, count, bytes)) return -EINVAL;
    Entry *src = best(s, base.ids, base.count);
    if (!src || src->count != base.count) return -ENOENT;
    Entry *e = begin_entry(s, target.ids, target.count, bytes);
    if (!e) return -ENOMEM;
    uint64_t cursor = 0;
    for (uint64_t i = 0; i < e->pages; ++i) {
        uint64_t pos = i * s->options.page_bytes;
        uint64_t n = bytes - pos;
        if (n > s->options.page_bytes) n = s->options.page_bytes;
        Page *old = i < src->pages ? src->part[i] : NULL;
        Page *part = edited_page(s, old, pos, n, edits, count, &cursor);
        if (!part) {
            discard(s, e);
            return -ENOMEM;
        }
        append(e, i, part);
    }
    int rc = publish(s, e);
    if (!rc) ++s->stats.forks;
    return rc;
}

static Record *lookup(Store *s, const uint32_t *ids, uint64_t count) {
    ++s->stats.requests;
    Entry *e = best(s, ids, count);
    if (!e) {
        ++s->stats.misses;
        return NULL;
    }
    Record *r = s->scratch;
    r->count = e->count;
    r->bytes = e->bytes;
    r->size = sizeof(*r) + e->count * 4 + e->bytes;
    copy(r->magic, "CTXASM01", 8);
    copy(r->domain, s->domain, sizeof(r->domain));
    r->reserved = 0;
    copy(r->ids, tokens(e), e->count * 4);
    uint8_t *dst = (uint8_t *)r + sizeof(*r) + e->count * 4;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        copy(dst, body(s, p), p->bytes);
        dst += p->bytes;
    }
    r->digest = cc_backend_digest(r);
    e->last = ++s->clock;
    *s->tier = CC_RAM;
    ++s->stats.ram_hits;
    s->stats.reused_tokens += e->count;
    return r;
}

static void close_store(Store *s) {
    if (s->entries)
        for (unsigned i = 0; i < s->options.slots; ++i)
            remove_entry(s, i);
    release(s->entries, s->options.slots * sizeof(Entry *));
    release(s->pages, s->capacity * sizeof(Page));
    release(s->arena, s->capacity * s->options.page_bytes);
    release(s->index, s->buckets * sizeof(Page *));
    release(s, sizeof(*s));
}

static uint64_t bind_files(Store *s, uint64_t fd, uint64_t files) {
    (void)s;
    (void)fd;
    return files == 0;
}

static const Methods methods = {
    .close = close_store, .save = save, .lookup = lookup, .bind = bind_files,
};

PUBLIC cc_cache *cc_create_paged(const cc_options *opts, const uint8_t domain[32]) {
    if (!opts || !domain || !opts->slots || opts->slots > CC_MAX_SLOTS ||
        opts->record_limit < CC_HEADER_BYTES + 5 || opts->record_limit > CC_MAX_RECORD_BYTES ||
        opts->page_bytes < 4096 || opts->page_bytes > (1u << 20) ||
        (opts->page_bytes & (opts->page_bytes - 1)) ||
        opts->io > CC_IO_RING || opts->storage_bytes || opts->ram_bytes < opts->page_bytes)
        return NULL;
    Store *s = reserve(sizeof(*s));
    if (!s) return NULL;
    s->ops = &methods;
    s->options = *opts;
    copy(s->domain, domain, sizeof(s->domain));
    uint64_t max_record = pages_for(s, opts->record_limit);
    uint64_t budget = opts->ram_bytes / opts->page_bytes;
    if (budget > max_record * opts->slots) budget = max_record * opts->slots;
    s->stats.ram_limit = budget * opts->page_bytes;
    s->capacity = budget + max_record; /* prepare before evicting */
    s->buckets = 256;
    while (s->buckets < s->capacity && s->buckets < 1048576) s->buckets *= 2;
    s->entries = reserve(opts->slots * sizeof(Entry *));
    s->pages = reserve(s->capacity * sizeof(Page));
    s->arena = reserve(s->capacity * opts->page_bytes);
    s->index = reserve(s->buckets * sizeof(Page *));
    cc_cache *c = NULL;
    if (s->entries && s->pages && s->arena && s->index)
        c = cc_create(1, opts->record_limit, domain);
    if (!c) {
        close_store(s);
        return NULL;
    }
    cc_backend_attach(c, s);
    return c;
}

PUBLIC int64_t cc_metrics_read(cc_cache *cache, cc_metrics *out) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !out) return -EINVAL;
    *out = s->stats;
    out->shared_pages = out->references - out->unique_pages;
    return 0;
}
