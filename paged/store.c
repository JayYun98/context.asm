#include "device.h"

_Static_assert(sizeof(cc_options) == 6 * 8 && sizeof(cc_metrics) == 34 * 8 &&
               sizeof(cc_catalog) == 12 * 8, "paged ABI 1");

PUBLIC uint32_t cc_paged_abi_version(void) {
    return CC_PAGED_ABI_VERSION;
}

static unsigned bucket(Store *s, uint64_t hash) {
    return hash & (s->buckets - 1);
}

static void unlink_ram(Store *s, Page *p) {
    if (p->older) p->older->newer = p->newer;
    else s->oldest = p->newer;
    if (p->newer) p->newer->older = p->older;
    else s->newest = p->older;
    p->older = p->newer = NULL;
}

void pc_touch(Store *s, Page *p) {
    if (p->resident) {
        if (s->newest == p) return;
        unlink_ram(s, p);
    } else {
        p->resident = 1;
        s->stats.ram_bytes += s->options.page_bytes;
    }
    p->older = s->newest;
    if (s->newest) s->newest->newer = p;
    else s->oldest = p;
    s->newest = p;
}

static void evict_ram(Store *s, Page *p) {
    pc_invalidate(s);
    unlink_ram(s, p);
    p->resident = 0;
    s->stats.ram_bytes -= s->options.page_bytes;
    os(__NR_madvise, (long)body(s, p), s->options.page_bytes, MADV_DONTNEED, 0, 0, 0);
}

void pc_trim(Store *s) {
    Page *p = s->oldest;
    while (p && s->stats.ram_bytes > s->stats.ram_limit) {
        Page *next = p->newer;
        if (p->stored) evict_ram(s, p);
        p = next;
    }
}

static Page *new_page(Store *s) {
    if (s->free) {
        Page *p = s->free;
        s->free = p->next;
        return p;
    }
    while (s->high < s->capacity && s->pages[s->high].refs) ++s->high;
    return s->high < s->capacity ? s->pages + s->high++ : NULL;
}

static Page *intern(Store *s, const void *data, uint32_t bytes) {
    uint64_t hash = pc_hash(data, bytes);
    Page **chain = s->index + bucket(s, hash);
    for (Page *p = *chain; p; p = p->next) {
        if (p->hash == hash && p->bytes == bytes && !pc_load(s, p) && equal(body(s, p), data, bytes)) {
            ++p->refs;
            return p;
        }
    }
    Page *p = new_page(s);
    if (!p) return NULL;
    *p = (Page){.refs = 1, .bytes = bytes, .hash = hash, .next = *chain};
    *chain = p;
    copy(body(s, p), data, bytes);
    pc_touch(s, p);
    ++s->stats.unique_pages;
    return p;
}

static void drop_page(Store *s, Page *p) {
    if (--p->refs) return;
    Page **chain = s->index + bucket(s, p->hash);
    while (*chain != p) chain = &(*chain)->next;
    *chain = p->next;
    pc_forget_device(s, p);
    if (p->resident) evict_ram(s, p);
    if (p->stored) pc_reclaim(s, p);
    p->stored = 0;
    if ((uint64_t)(p - s->pages) < s->high) {
        p->next = s->free;
        s->free = p;
    }
    --s->stats.unique_pages;
}

void pc_drop(Store *s, Entry *e) {
    if (!e) return;
    for (uint64_t i = 0; i < e->pages; ++i)
        if (e->part[i]) drop_page(s, e->part[i]);
    release(e, footprint(e->count, e->pages));
}

static void remove_entry(Store *s, unsigned slot) {
    Entry *e = s->entries[slot];
    if (!e) return;
    pc_stale_entry(s, e);
    s->stats.references -= e->pages;
    s->stats.logical_bytes -= e->bytes;
    --s->stats.checkpoints;
    s->entries[slot] = NULL;
    pc_drop(s, e);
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

Entry *pc_best(Store *s, const void *ids, uint64_t count) {
    Entry *match = NULL;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = s->entries[i];
        if (e && e->count <= count && (!match || e->count > match->count) &&
            equal(tokens(e), ids, 4 * e->count)) match = e;
    }
    return match;
}

Entry *pc_entry(Store *s, const void *ids, uint64_t count, uint64_t bytes) {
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

int pc_reference(Store *s, Entry *e, uint64_t i, uint64_t id, uint64_t hash) {
    if (id >= s->capacity) return -EBADMSG;
    Page *p = s->pages + id;
    uint64_t bytes = e->bytes - i * s->options.page_bytes;
    if (bytes > s->options.page_bytes) bytes = s->options.page_bytes;
    if (p->refs) {
        if (p->hash != hash || p->bytes != bytes) return -EBADMSG;
        ++p->refs;
    } else {
        Page **chain = s->index + bucket(s, hash);
        *p = (Page){.refs = 1, .bytes = bytes, .hash = hash, .next = *chain, .stored = 1};
        *chain = p;
        ++s->stats.unique_pages;
    }
    append(e, i, p);
    return 0;
}

void pc_install(Store *s, unsigned slot, Entry *e) {
    s->entries[slot] = e;
    s->stats.logical_bytes += e->bytes;
    s->stats.references += e->pages;
    ++s->stats.checkpoints;
}

static void clear_import(Store *s) {
    if (!s->imported) return;
    s->stats.ram_bytes -= s->imported->size;
    release((uint8_t *)s->imported - 8, s->imported->size + 8);
    s->imported = NULL;
}

void pc_clear(Store *s) {
    clear_import(s);
    if (s->entries)
        for (unsigned i = 0; i < s->options.slots; ++i)
            remove_entry(s, i);
    s->stats.storage_bytes = 0;
    s->clock = 0;
    s->high = 0;
    s->free = NULL;
}

/* Select victims against prospective references. No committed page is
   released until the replacement catalog is durable. */
static int plan_slots(Store *s, Entry *e, unsigned slot, Entry **plan, uint64_t limit) {
    if (e && e->distinct > limit) return -ENOSPC;
    uint64_t unique = 0;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *v = plan[i] = i == slot ? e : s->entries[i];
        if (v)
            for (uint64_t j = 0; j < v->pages; ++j)
                v->part[j]->projected = 0;
    }
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *v = plan[i];
        if (v)
            for (uint64_t j = 0; j < v->pages; ++j)
                unique += v->part[j]->projected++ == 0;
    }
    while (unique > limit) {
        unsigned victim = s->options.slots;
        for (unsigned i = 0; i < s->options.slots; ++i)
            if (i != slot && plan[i] &&
                (victim == s->options.slots || plan[i]->last < plan[victim]->last))
                victim = i;
        if (victim == s->options.slots) return -ENOSPC;
        Entry *old = plan[victim];
        for (uint64_t j = 0; j < old->pages; ++j)
            unique -= --old->part[j]->projected == 0;
        plan[victim] = NULL;
    }
    return 0;
}

int pc_rebudget(Store *s, uint64_t ram, uint64_t storage) {
    if (s->imported && ram < s->imported->size) return -EBUSY;
    uint64_t limit = (s->fd < 0 ? ram : storage) / s->options.page_bytes;
    if (s->stats.unique_pages > limit) {
        Entry *plan[CC_MAX_SLOTS];
        int rc = plan_slots(s, NULL, CC_MAX_SLOTS, plan, limit);
        if (rc) return rc;
        if (s->fd >= 0) {
            unsigned i = 0;
            while (i < s->options.slots && !plan[i]) ++i;
            if (i == s->options.slots) return -ENOSPC;
            rc = pc_commit(s, plan, NULL);
            if (rc) return rc;
        }
        pc_invalidate(s);
        for (unsigned i = 0; i < s->options.slots; ++i) {
            if (!s->entries[i] || plan[i]) continue;
            ++s->stats.evictions;
            remove_entry(s, i);
        }
        if (s->fd >= 0) s->stats.storage_bytes = s->stats.unique_pages * s->options.page_bytes;
    }
    if (ram < s->stats.ram_limit) pc_invalidate(s);
    s->stats.storage_limit = storage;
    s->stats.ram_limit = ram;
    pc_trim(s);
    return s->fault;
}

static int imported_matches(Store *s, const void *ids, uint64_t count) {
    return s->imported && s->imported->count == count && equal(s->imported->ids, ids, count * 4);
}

static int publish(Store *s, Entry *e) {
    Entry *plan[CC_MAX_SLOTS];
    unsigned slot = destination(s, tokens(e), e->count);
    uint64_t limit = s->fd < 0 ? s->stats.ram_limit : s->stats.storage_limit;
    int rc = plan_slots(s, e, slot, plan, limit / s->options.page_bytes);
    if (!rc && s->fd >= 0) rc = pc_commit(s, plan, e);
    if (rc) {
        pc_drop(s, e);
        pc_trim(s);
        *s->status = rc;
        return rc;
    }
    pc_invalidate(s);
    for (unsigned i = 0; i < s->options.slots; ++i) {
        if (!s->entries[i] || plan[i] == s->entries[i]) continue;
        if (!same(s->entries[i], tokens(e), e->count)) ++s->stats.evictions;
        remove_entry(s, i);
    }
    if (imported_matches(s, tokens(e), e->count)) clear_import(s);
    pc_install(s, slot, e);
    if (s->fd >= 0) s->stats.storage_bytes = s->stats.unique_pages * s->options.page_bytes;
    pc_trim(s);
    ++s->stats.captures;
    *s->status = s->fault;
    return 0;
}

static uint64_t save(Store *s, const Record *record, int persist) {
    if (s->readonly) {
        *s->status = -EROFS;
        return 0;
    }
    if (!persist && s->fd >= 0) {
        /* Unflushed peer imports must not change the directory. Reserve
           one complete, evictable staging record until explicit flush. */
        if (record->size > s->stats.ram_limit) {
            *s->status = -ENOSPC;
            return 0;
        }
        uint8_t *tmp = reserve(record->size + 8);
        if (!tmp) {
            *s->status = -ENOMEM;
            return 0;
        }
        copy(tmp + 8, record, record->size);
        Entry *shadow = pc_best(s, (const uint8_t *)record + sizeof(*record), record->count);
        if (shadow && shadow->count == record->count) pc_stale_entry(s, shadow);
        pc_invalidate(s);
        clear_import(s);
        s->imported = (Record *)(tmp + 8);
        s->stats.ram_bytes += record->size;
        pc_trim(s);
        *s->status = s->fault;
        return 1;
    }
    const uint8_t *ids = (const uint8_t *)record + sizeof(*record);
    const uint8_t *ptr = ids + 4 * record->count;
    Entry *e = pc_entry(s, ids, record->count, record->bytes);
    if (!e) {
        *s->status = -ENOMEM;
        return 0;
    }
    uint64_t left = record->bytes;
    for (uint64_t i = 0; i < e->pages; ++i) {
        uint64_t bytes = left < s->options.page_bytes ? left : s->options.page_bytes;
        Page *p = intern(s, ptr, bytes);
        if (!p) {
            pc_drop(s, e);
            pc_trim(s);
            *s->status = -ENOMEM;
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
                         const cc_edit *edits, uint64_t count, uint64_t *cursor, int *error) {
    uint64_t end = start + bytes;
    if (p && p->bytes == bytes && (*cursor == count || edits[*cursor].offset >= end)) {
        ++p->refs;
        return p;
    }
    if (*cursor < count) {
        const cc_edit *r = &edits[*cursor];
        uint64_t stop = r->offset + r->bytes;
        if (r->offset <= start && stop >= end) {
            if (stop == end) ++*cursor;
            return intern(s, (const uint8_t *)r->data + (start - r->offset), bytes);
        }
    }
    uint8_t *dst = (uint8_t *)s->scratch;
    uint64_t keep = p ? (p->bytes < bytes ? p->bytes : bytes) : 0;
    if (keep) {
        int rc = pc_load(s, p);
        if (rc) {
            ++s->stats.rejected;
            *error = rc;
            return NULL;
        }
        copy(dst, body(s, p), keep);
    }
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
    if (s->readonly) return -EROFS;
    /* An attached import shadows a committed key for reads. A fork is a
       publication, so require an explicit decision to persist that import. */
    if (imported_matches(s, base.ids, base.count)) return *s->status = -EAGAIN;
    Entry *src = pc_best(s, base.ids, base.count);
    if (!src || src->count != base.count) return -ENOENT;
    Entry *e = pc_entry(s, target.ids, target.count, bytes);
    if (!e) return -ENOMEM;
    uint64_t cursor = 0;
    for (uint64_t i = 0; i < e->pages; ++i) {
        uint64_t pos = i * s->options.page_bytes;
        uint64_t n = bytes - pos;
        if (n > s->options.page_bytes) n = s->options.page_bytes;
        Page *old = i < src->pages ? src->part[i] : NULL;
        int error = -ENOMEM;
        Page *part = edited_page(s, old, pos, n, edits, count, &cursor, &error);
        if (!part) {
            pc_drop(s, e);
            pc_trim(s);
            *s->status = error;
            return error;
        }
        append(e, i, part);
    }
    int rc = publish(s, e);
    if (!rc) ++s->stats.forks;
    return rc;
}

static int64_t flush_store(Store *s, const uint32_t *ids, uint64_t count) {
    if (s->readonly) return *s->status = -EROFS;
    int rc = -EINVAL;
    if (s->fd >= 0) {
        if (imported_matches(s, ids, count)) {
            if (save(s, s->imported, 1)) return *s->status;
            rc = *s->status ? *s->status : -ENOMEM;
        } else {
            Entry *e = pc_best(s, ids, count);
            if (e && e->count == count) rc = s->fault;
        }
    }
    *s->status = rc;
    return rc;
}

/* Only materialize the most recent distinct pages that can stay resident.
   Until the entire request validates, neither replace nor evict RAM pages.
   A cache smaller than the record still needs just one assembly buffer. */
static void retain(Store *s, Entry *e, const uint8_t *state) {
    uint64_t staged = s->imported ? s->imported->size : 0;
    uint64_t keep = (s->stats.ram_limit - staged) / s->options.page_bytes;
    if (!keep) return;
    uint64_t skip = e->distinct > keep ? e->distinct - keep : 0;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (i != p->read_index) continue;
        if (skip) {
            --skip;
            continue;
        }
        if (!p->resident) copy(body(s, p), state + i * s->options.page_bytes, p->bytes);
        pc_touch(s, p);
        if (s->stats.ram_bytes > s->stats.ram_limit) pc_trim(s);
    }
}

static int contiguous(Store *s, Entry *e) {
    if (s->device || e->distinct != e->pages) return 0;
    uint64_t start = e->part[0] - s->pages;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (!p->resident || (uint64_t)(p - s->pages) != start + i) return 0;
    }
    return 1;
}

static Record *lookup(Store *s, const uint32_t *ids, uint64_t count, unsigned mode,
                      const void **borrowed) {
    ++s->stats.requests;
    pc_progress(s, 0);
    Entry *e = pc_best(s, ids, count);
    if (mode == 3 && e && e->count != count) e = NULL;
    if (s->imported && s->imported->count <= count &&
        (mode != 3 || s->imported->count == count) &&
        (!e || e->count <= s->imported->count) && imported_matches(s, ids, s->imported->count)) {
        *s->tier = CC_RAM;
        ++s->stats.ram_hits;
        s->stats.reused_tokens += s->imported->count;
        return s->imported;
    }
    if (!e) {
        ++s->stats.misses;
        return NULL;
    }
    Record *r = s->scratch;
    r->count = e->count;
    r->bytes = e->bytes;
    if (mode >= 2 && contiguous(s, e)) {
        for (uint64_t i = 0; i < e->pages; ++i) pc_touch(s, e->part[i]);
        *borrowed = body(s, e->part[0]);
        *s->tier = CC_RAM;
        ++s->stats.ram_hits;
        s->stats.reused_tokens += e->count;
        e->last = ++s->clock;
        return r;
    }
    r->size = sizeof(*r) + e->count * 4 + e->bytes;
    copy(r->magic, "CTXASM01", 8);
    copy(r->domain, s->domain, sizeof(r->domain));
    r->reserved = 0;
    copy(r->ids, tokens(e), e->count * 4);
    uint64_t epoch = ++s->clock;
    unsigned sources = 0;
    uint8_t *dst = (uint8_t *)r + sizeof(*r) + e->count * 4;
    const uint8_t *state = dst;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (p->seen == epoch) {
            copy(dst, state + p->read_index * s->options.page_bytes, p->bytes);
            dst += p->bytes;
            continue;
        }
        if (pc_device_read(s, p, dst)) {
            sources |= 1u << CC_DEVICE;
        } else if (p->resident) {
            sources |= 1u << CC_RAM;
            copy(dst, body(s, p), p->bytes);
        } else if (!pc_read_page(s, p, dst)) {
            sources |= 1u << CC_FILE;
        } else {
            ++s->stats.rejected;
            ++s->stats.misses;
            return NULL;
        }
        p->seen = epoch;
        p->read_index = i;
        dst += p->bytes;
    }
    /* Portable records need a checksum. Borrow/match only expose the
       already checked page bytes to the engine. */
    if (mode == 1) r->digest = cc_backend_digest(r);
    e->last = ++s->clock;
    retain(s, e, state);
    pc_promote(s, e, state);
    if (sources == (1u << CC_RAM)) {
        *s->tier = CC_RAM;
        ++s->stats.ram_hits;
    } else if (sources == (1u << CC_FILE)) {
        *s->tier = CC_FILE;
        ++s->stats.file_hits;
    } else if (sources == (1u << CC_DEVICE)) {
        *s->tier = CC_DEVICE;
        ++s->stats.device_hits;
    } else {
        *s->tier = CC_MIXED;
        ++s->stats.mixed_hits;
    }
    s->stats.reused_tokens += e->count;
    return r;
}

static void close_store(Store *s) {
    pc_detach(s);
    pc_close_device(s);
    release(s->entries, s->options.slots * sizeof(Entry *));
    release(s->pages, s->capacity * sizeof(Page));
    release(s->arena, s->capacity * s->options.page_bytes);
    release(s->index, s->buckets * sizeof(Page *));
    release(s, sizeof(*s));
}

static const Methods methods = {
    .close = close_store, .save = save, .lookup = lookup, .bind = pc_bind,
    .flush = flush_store, .submit = pc_submit, .complete = pc_complete, .prefetch = pc_hint,
};

PUBLIC cc_cache *cc_create_paged(const cc_options *opts, const uint8_t domain[32]) {
    if (!opts || !domain || !opts->slots || opts->slots > CC_MAX_SLOTS ||
        opts->record_limit < CC_HEADER_BYTES + 5 || opts->record_limit > CC_MAX_RECORD_BYTES ||
        opts->page_bytes < 4096 || opts->page_bytes > (1u << 20) ||
        (opts->page_bytes & (opts->page_bytes - 1)) ||
        opts->io > CC_IO_RING || (opts->storage_bytes && opts->storage_bytes < opts->page_bytes) ||
        (!opts->storage_bytes && opts->ram_bytes < opts->page_bytes))
        return NULL;
    Store *s = reserve(sizeof(*s));
    if (!s) return NULL;
    s->dir = s->fd = -1;
    s->ops = &methods;
    s->options = *opts;
    copy(s->domain, domain, sizeof(s->domain));
    uint64_t max_record = pages_for(s, opts->record_limit);
    uint64_t budget = opts->ram_bytes / opts->page_bytes;
    if (budget > max_record * opts->slots) budget = max_record * opts->slots;
    s->stats.ram_limit = budget * opts->page_bytes;
    uint64_t disk = opts->storage_bytes / opts->page_bytes;
    if (disk > max_record * opts->slots) disk = max_record * opts->slots;
    s->stats.storage_limit = disk * opts->page_bytes;
    s->ram_ceiling = s->stats.ram_limit;
    s->storage_ceiling = s->stats.storage_limit;
    s->capacity = (disk > budget ? disk : budget) + max_record; /* prepare before evicting */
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

PUBLIC int64_t cc_key_at(cc_cache *cache, uint64_t index, cc_span *key, uint64_t *bytes) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !key || !bytes) return -EINVAL;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = s->entries[i];
        if (!e || index--) continue;
        *key = (cc_span){tokens(e), e->count};
        *bytes = e->bytes;
        return 0;
    }
    return -ENOENT;
}
