#include "device.h"

#define BATCH_ITEMS 128u
#define BATCH_BYTES (128ull << 20)
#define SMALL_ENTRY 256u

/* One catalog plus one in-flight publication. Large entries keep their
   individual mappings; common short keys share the slot table's mapping. */
static size_t table_size(Store *s) {
    uint64_t slots = s->options.slots;
    uint64_t extra = slots < BATCH_ITEMS ? slots : BATCH_ITEMS;
    return slots * sizeof(Entry *) + (slots + extra) * SMALL_ENTRY;
}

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

static void uncharge_ram(Store *s, Page *p) {
    unlink_ram(s, p);
    p->resident = 0;
    s->stats.ram_bytes -= s->options.page_bytes;
}

static void discard_ram(Store *s, Page *p) {
    uncharge_ram(s, p);
    os(__NR_madvise, (long)body(s, p), s->options.page_bytes, MADV_DONTNEED, 0, 0, 0);
}

static void discard_run(Store *s, Page *first, uint64_t count) {
    pc_invalidate(s);
    os(__NR_madvise, (long)body(s, first), count * s->options.page_bytes, MADV_DONTNEED, 0, 0, 0);
}

static void trim_to(Store *s, uint64_t limit) {
    Page *p = s->oldest;
    while (p && s->stats.ram_bytes > limit) {
        if (!p->stored) {
            p = p->newer;
            continue;
        }
        Page *first = p;
        uint64_t count = 0;
        do {
            Page *next = p->newer;
            uncharge_ram(s, p);
            ++count;
            p = next;
        } while (p && p->stored && s->stats.ram_bytes > limit &&
                 p == first + count);
        discard_run(s, first, count);
    }
}

void pc_trim(Store *s) {
    trim_to(s, s->stats.ram_limit);
}

static Page *new_page(Store *s) {
    Page **list = s->free ? &s->free : &s->spare;
    if (*list) {
        Page *p = *list;
        *list = p->next;
        return p;
    }
    uint64_t limit = s->fd < 0 ? s->capacity : s->file_extents;
    while (s->high < limit && s->pages[s->high].refs) ++s->high;
    return s->high < limit ? s->pages + s->high++ : NULL;
}

static void recycle_page(Store *s, Page *p) {
    uint64_t id = p - s->pages;
    if (id < s->high) {
        Page **list = s->fd < 0 || id < s->legacy_extents ? &s->free : &s->spare;
        p->next = *list;
        *list = p;
    }
}

static void cancel_fill(Store *s, Page *p) {
    os(__NR_madvise, (long)body(s, p), s->options.page_bytes, MADV_DONTNEED, 0, 0, 0);
    recycle_page(s, p);
}

static Page *intern(Store *s, const void *data, uint32_t bytes, int staging, Page *filled) {
    uint64_t hash = pc_hash(data, bytes);
    Page **chain = s->index + bucket(s, hash);
    for (Page *p = *chain; p; p = p->next) {
        if (p->hash != hash || p->bytes != bytes) continue;
        if (staging && !s->stats.ram_limit && !p->staged && !p->resident) {
            /* Check a cold candidate once, without retaining an arena page.
               Later references can compare the verified input until commit. */
            if (pc_read_page(s, p, s->scratch) || !equal(s->scratch, data, bytes)) continue;
            p->staged = data;
        } else {
            if (!p->staged && (!staging || !p->resident) && pc_load(s, p)) continue;
            if (!equal(p->staged ? p->staged : body(s, p), data, bytes)) continue;
        }
        if (filled) cancel_fill(s, filled);
        ++p->refs;
        return p;
    }
    Page *p = filled ? filled : new_page(s);
    if (!p) return NULL;
    *p = (Page){.refs = 1, .bytes = bytes, .hash = hash, .next = *chain};
    *chain = p;
    if (staging && !s->stats.ram_limit) {
        p->staged = data;
    } else {
        if (!filled) copy(body(s, p), data, bytes);
        pc_touch(s, p);
    }
    ++s->stats.unique_pages;
    return p;
}

static int unref_page(Store *s, Page *p) {
    p->staged = NULL; /* rollback can leave a committed reference alive */
    if (--p->refs) return 0;
    Page **chain = s->index + bucket(s, p->hash);
    while (*chain != p) chain = &(*chain)->next;
    *chain = p->next;
    pc_forget_device(s, p);
    --s->stats.unique_pages;
    return 1;
}

void pc_drop(Store *s, Entry *e) {
    if (!e) return;
    Page *ram = NULL, *file = NULL;
    uint64_t resident = 0, stored = 0;
    /* Both free lists are stacks. Return each run in reverse for ascending reuse. */
    for (uint64_t i = e->pages; i; --i) {
        Page *p = e->part[i - 1];
        if (!p || !unref_page(s, p)) continue;
        if (p->resident) {
            if (resident && p + 1 != ram) {
                discard_run(s, ram, resident);
                resident = 0;
            }
            uncharge_ram(s, p);
            ram = p;
            ++resident;
        }
        if (p->stored) {
            if (stored && p + 1 != file) {
                pc_reclaim(s, file, stored);
                stored = 0;
            }
            p->stored = 0;
            file = p;
            ++stored;
        }
        recycle_page(s, p);
    }
    if (resident) discard_run(s, ram, resident);
    if (stored) pc_reclaim(s, file, stored);
    size_t n = footprint(e->count, e->pages);
    if (n > SMALL_ENTRY) release(e, n);
    else {
        e->next_free = s->free_entries;
        s->free_entries = e;
    }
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

static unsigned victim_slot(Store *s, Entry **plan, int allow_empty) {
    unsigned victim = s->options.slots;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = plan[i];
        if (e != s->entries[i]) continue;
        if (!e) {
            if (allow_empty) victim = i;
        } else if (victim == s->options.slots || (plan[victim] && e->last < plan[victim]->last))
            victim = i;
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
    size_t size = footprint(count, n);
    Entry *e = size > SMALL_ENTRY ? reserve(size) : s->free_entries;
    if (!e) return NULL;
    if (size <= SMALL_ENTRY) {
        s->free_entries = e->next_free;
        e->distinct = 0;
        for (uint64_t i = 0; i < n; ++i) e->part[i] = NULL;
    }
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
    if (id >= s->file_extents) return -EBADMSG;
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
    s->free = s->spare = NULL;
}

/* Select victims against prospective references. No committed page is
   released until the replacement catalog is durable. */
static int plan_slots(Store *s, Entry **incoming, unsigned count, Entry **plan, uint64_t limit) {
    copy(plan, s->entries, s->options.slots * sizeof(*plan));
    Entry *insert[BATCH_ITEMS];
    unsigned pending = 0;
    for (unsigned j = 0; j < count; ++j) {
        Entry *e = incoming[j];
        if (e->distinct > limit) return -ENOSPC;
        unsigned i = 0;
        while (i < s->options.slots && !same(s->entries[i], tokens(e), e->count)) ++i;
        if (i == s->options.slots) insert[pending++] = e;
        else plan[i] = e;
    }
    for (unsigned j = 0; j < pending; ++j) {
        unsigned i = victim_slot(s, plan, 1);
        if (i == s->options.slots) return -ENOSPC;
        plan[i] = insert[j];
    }
    uint64_t unique = 0;
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *v = plan[i];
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
        unsigned victim = victim_slot(s, plan, 0);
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
        int rc = plan_slots(s, NULL, 0, plan, limit);
        if (rc) return rc;
        if (s->fd >= 0) {
            unsigned i = 0;
            while (i < s->options.slots && !plan[i]) ++i;
            if (i == s->options.slots) return -ENOSPC;
            rc = pc_commit(s, plan, NULL, 0);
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

static int publish(Store *s, Entry **incoming, unsigned count) {
    Entry *plan[CC_MAX_SLOTS];
    uint64_t limit = s->fd < 0 ? s->stats.ram_limit : s->stats.storage_limit;
    int rc = plan_slots(s, incoming, count, plan, limit / s->options.page_bytes);
    if (!rc && s->fd >= 0) rc = pc_commit(s, plan, incoming, count);
    if (rc) return rc;
    pc_invalidate(s);
    for (unsigned i = 0; i < s->options.slots; ++i) {
        Entry *e = plan[i];
        if (e == s->entries[i]) continue;
        if (s->entries[i] && (!e || !same(s->entries[i], tokens(e), e->count)))
            ++s->stats.evictions;
        remove_entry(s, i);
        if (e) {
            if (imported_matches(s, tokens(e), e->count)) clear_import(s);
            pc_install(s, i, e);
        }
    }
    if (s->fd >= 0) s->stats.storage_bytes = s->stats.unique_pages * s->options.page_bytes;
    s->stats.captures += count;
    *s->status = s->fault;
    return 0;
}

static int publish_one(Store *s, Entry *e) {
    int rc = publish(s, &e, 1);
    if (rc) {
        pc_drop(s, e);
        *s->status = rc;
    }
    pc_trim(s);
    return rc;
}

static int fill_entry(Store *s, Entry *e, const uint8_t *ptr, int staging) {
    uint64_t left = e->bytes;
    for (uint64_t i = 0; i < e->pages; ++i) {
        uint64_t bytes = left < s->options.page_bytes ? left : s->options.page_bytes;
        Page *p = intern(s, ptr, bytes, staging, NULL);
        if (!p) return staging ? -ENOSPC : -ENOMEM;
        append(e, i, p);
        ptr += bytes;
        left -= bytes;
    }
    return 0;
}

/* NASM has validated count and record size. Copy IDs, then intern each
   page before publishing. No reference to the caller's bytes escapes. */
static uint64_t put(Store *s, const void *ids, uint64_t count,
                    const void *ptr, uint64_t bytes) {
    if (s->readonly) {
        *s->status = -EROFS;
        return 0;
    }
    Entry *e = pc_entry(s, ids, count, bytes);
    if (!e) {
        *s->status = -ENOMEM;
        return 0;
    }
    int rc = fill_entry(s, e, ptr, 0);
    if (rc) {
        pc_drop(s, e);
        pc_trim(s);
        *s->status = rc;
        return 0;
    }
    return !publish_one(s, e);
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
    const uint8_t *src = (const uint8_t *)record + sizeof(*record);
    return put(s, src, record->count, src + 4 * record->count, record->bytes);
}

static int validate_batch(Store *s, const cc_put_item *items, uint64_t count) {
    if (s->readonly) return -EROFS;
    if (s->fd < 0 || !items || !count) return -EINVAL;
    if (s->fault) return s->fault;
    if (count > BATCH_ITEMS || count > s->options.slots) return -ENOSPC;
    uint64_t total = 0, pages = 0;
    for (uint64_t i = 0; i < count; ++i) {
        cc_span key = items[i].key;
        uint64_t bytes = items[i].bytes;
        if (!key.ids || !key.count || key.count > CC_MAX_TOKENS ||
            !items[i].data || !bytes || bytes > s->options.record_limit) return -EINVAL;
        uint64_t size = sizeof(Record) + 4 * key.count + bytes;
        if (size > s->options.record_limit) return -EINVAL;
        total += size;
        pages += pages_for(s, bytes);
        for (uint64_t j = 0; j < i; ++j)
            if (items[j].key.count == key.count && equal(items[j].key.ids, key.ids, 4 * key.count))
                return -EINVAL;
    }
    if (total > BATCH_BYTES || pages > BATCH_BYTES / s->options.page_bytes) return -ENOSPC;
    if (s->clock > UINT64_MAX - count || s->generation == UINT64_MAX) return -EOVERFLOW;
    return 0;
}

PUBLIC int64_t cc_put_many(cc_cache *cache, const cc_put_item *items, uint64_t count) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s) return -EINVAL;
    int rc = validate_batch(s, items, count);
    if (rc) return *s->status = rc;

    Entry *incoming[BATCH_ITEMS];
    Page *tail = s->newest;
    unsigned n = 0;
    while (n < count) {
        const cc_put_item *item = items + n;
        Entry *e = pc_entry(s, item->key.ids, item->key.count, item->bytes);
        if (!e) {
            rc = -ENOMEM;
            break;
        }
        incoming[n++] = e;
        rc = fill_entry(s, e, item->data, 1);
        if (rc) break;
    }
    if (!rc) rc = publish(s, incoming, n);
    if (rc) {
        while (s->newest != tail) discard_ram(s, s->newest);
        while (n) pc_drop(s, incoming[--n]);
        return *s->status = rc;
    }
    if (s->stats.ram_limit)
        for (unsigned i = 0; i < n; ++i)
            for (uint64_t j = 0; j < incoming[i]->pages; ++j)
                pc_touch(s, incoming[i]->part[j]);
    pc_trim(s);
    return 0;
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
            return intern(s, (const uint8_t *)r->data + (start - r->offset), bytes, 0, NULL);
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
    return intern(s, dst, bytes, 0, NULL);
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
    int rc = publish_one(s, e);
    if (!rc) ++s->stats.forks;
    return rc;
}

static uint64_t region_size(Entry *src, const cc_region *regions, uint64_t count, uint64_t limit) {
    if (!regions || count > src->bytes) return 0;
    uint64_t end = 0, bytes = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const cc_region *r = regions + i;
        if (r->parent_offset != end || !r->parent_bytes || r->parent_bytes > src->bytes - end ||
            (r->bytes && !r->data) || r->bytes > limit) return 0;
        end += r->parent_bytes;
        if (r->op == CC_REGION_APPEND) bytes += r->parent_bytes;
        else if (r->op != CC_REGION_REPLACE || !r->bytes) return 0;
        bytes += r->bytes;
        if (bytes > limit) return 0;
    }
    return end == src->bytes ? bytes : 0;
}

typedef struct {
    uint64_t pos;
    Page *frame;
} RegionFill;

static int append_span(Store *s, Entry *dst, RegionFill *fill, Entry *src,
                       uint64_t offset, const uint8_t *data, uint64_t bytes) {
    uint64_t page = s->options.page_bytes;
    while (bytes) {
        uint64_t index = fill->pos / page, used = fill->pos % page;
        uint64_t size = dst->bytes - index * page;
        if (size > page) size = page;
        uint64_t n = size - used;
        if (n > bytes) n = bytes;
        Page *p = NULL;
        const uint8_t *input = data;
        if (src) {
            Page *old = src->part[offset / page];
            uint64_t skip = offset % page;
            if (n > old->bytes - skip) n = old->bytes - skip;
            if (n == size && n == old->bytes) {
                ++old->refs;
                p = old;
            } else {
                int rc = pc_load(s, old);
                if (rc) {
                    ++s->stats.rejected;
                    return rc;
                }
                input = body(s, old) + skip;
            }
            offset += n;
        } else data += n;
        if (n < size) {
            if (!used) {
                fill->frame = new_page(s);
                if (!fill->frame) return -ENOMEM;
            }
            uint8_t *out = body(s, fill->frame);
            copy(out + used, input, n);
            if (used + n == size) {
                p = intern(s, out, size, 0, fill->frame);
                fill->frame = NULL;
            }
        } else if (!p) {
            p = intern(s, input, size, !src && s->fd >= 0, NULL);
        }
        if (used + n == size) {
            if (!p) return -ENOMEM;
            append(dst, index, p);
        }
        fill->pos += n;
        bytes -= n;
    }
    return 0;
}

PUBLIC int64_t cc_capture_regions(cc_cache *cache, cc_span parent, cc_span child,
                                  const cc_region *regions, uint64_t count) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !parent.ids || !child.ids || !parent.count || child.count <= parent.count ||
        child.count > CC_MAX_TOKENS || !equal(parent.ids, child.ids, 4 * parent.count))
        return -EINVAL;
    if (s->readonly) return -EROFS;
    if (s->fault) return s->fault;
    if (imported_matches(s, parent.ids, parent.count) || imported_matches(s, child.ids, child.count))
        return *s->status = -EAGAIN;
    Entry *src = pc_best(s, parent.ids, parent.count);
    if (!src || src->count != parent.count) return -ENOENT;
    uint64_t header = sizeof(Record) + 4 * child.count;
    if (header >= s->options.record_limit) return -EINVAL;
    uint64_t bytes = region_size(src, regions, count, s->options.record_limit - header);
    if (!bytes) return -EINVAL;
    if (s->clock == UINT64_MAX) return -EOVERFLOW;
    Entry *dst = pc_entry(s, child.ids, child.count, bytes);
    if (!dst) return -ENOMEM;
    RegionFill fill = {0};
    uint64_t start = 0;
    int rc = 0;
    for (uint64_t i = 0; i < count && !rc; ++i) {
        const cc_region *r = regions + i;
        if (!r->bytes) continue;
        uint64_t end = r->parent_offset + r->parent_bytes;
        uint64_t keep = r->op == CC_REGION_APPEND ? end : r->parent_offset;
        rc = append_span(s, dst, &fill, src, start, NULL, keep - start);
        if (!rc) rc = append_span(s, dst, &fill, NULL, 0, r->data, r->bytes);
        start = end;
    }
    if (!rc) rc = append_span(s, dst, &fill, src, start, NULL, src->bytes - start);
    if (rc) {
        if (fill.frame) cancel_fill(s, fill.frame);
        pc_drop(s, dst);
        pc_trim(s);
        return *s->status = rc;
    }
    rc = publish_one(s, dst);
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
    /* Protect the retained tail before making room. Otherwise a missing
       first page can evict a later hit, forcing another copy and eviction. */
    uint64_t skip = e->distinct > keep ? e->distinct - keep : 0;
    uint64_t start = 0;
    while (skip) {
        if (e->part[start]->read_index == start) --skip;
        ++start;
    }
    uint64_t need = 0;
    for (uint64_t i = start; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (i != p->read_index) continue;
        if (p->resident) pc_touch(s, p);
        else need += s->options.page_bytes;
    }
    if (!need) return;
    trim_to(s, s->stats.ram_limit - need);
    /* Rebuild recency in original page order, independent of the hit mix. */
    for (uint64_t i = start; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (i != p->read_index) continue;
        if (!p->resident) copy(body(s, p), state + i * s->options.page_bytes, p->bytes);
        pc_touch(s, p);
    }
}

/* Use a direct view only for a single run in one tier. A cold run needs
   enough free RAM to keep every page without evicting existing entries. */
static int contiguous_tier(Store *s, Entry *e) {
    if (s->device || e->distinct != e->pages) return CC_MISS;
    Page *first = e->part[0];
    if (!first->resident && (s->stats.ram_bytes > s->stats.ram_limit ||
        e->pages > (s->stats.ram_limit - s->stats.ram_bytes) / s->options.page_bytes))
        return CC_MISS;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (p->resident != first->resident || p - first != (ptrdiff_t)i) return CC_MISS;
    }
    return first->resident ? CC_RAM : CC_FILE;
}

/* Bound the interval between verifications. Stop at repeats, tier
   boundaries and holes. Only disposable host staging uses read runs. */
#ifndef PC_STAGE_WINDOW
#define PC_STAGE_WINDOW (1u << 20)
#endif
static uint64_t read_run(Store *s, Entry *e, uint64_t i, uint64_t epoch) {
    uint64_t n = 1;
    while (n < PC_STAGE_WINDOW / s->options.page_bytes && i + n < e->pages) {
        Page *p = e->part[i + n];
        if (p != e->part[i + n - 1] + 1 || !p->stored || p->resident ||
            (epoch && p->seen == epoch)) break;
        ++n;
    }
    return n;
}

static Record *lookup_into(Store *s, const uint32_t *ids, uint64_t count, unsigned mode,
                           const void **borrowed, uint8_t *stage, uint64_t capacity) {
    ++s->stats.requests;
    pc_progress(s, 0);
    Entry *e = pc_best(s, ids, count);
    if (mode == 3 && e && e->count != count) e = NULL;
    if (s->imported && s->imported->count <= count &&
        (mode != 3 || s->imported->count == count) &&
        (!e || e->count <= s->imported->count) && imported_matches(s, ids, s->imported->count)) {
        if (stage && s->imported->bytes > capacity) {
            ++s->stats.misses;
            return NULL;
        }
        *s->tier = CC_RAM;
        ++s->stats.ram_hits;
        s->stats.reused_tokens += s->imported->count;
        return s->imported;
    }
    if (!e || (stage && e->bytes > capacity)) {
        ++s->stats.misses;
        return NULL;
    }
    Record *r = s->scratch;
    r->count = e->count;
    r->bytes = e->bytes;
    int direct = mode >= 2 ? contiguous_tier(s, e) : CC_MISS;
    if (direct) {
        uint8_t *base = body(s, e->part[0]);
        if (direct == CC_FILE) {
            /* These frames are all nonresident. Publish only after the
               last page passes, so a partial read cannot seed RAM hits. */
            for (uint64_t i = 0; i < e->pages;) {
                Page *p = e->part[i];
                uint64_t n = stage ? read_run(s, e, i, 0) : 1;
                i += n;
                if (!p->stored || pc_read_run(s, p, n, body(s, p))) {
                    os(__NR_madvise, (long)base, i * s->options.page_bytes,
                       MADV_DONTNEED, 0, 0, 0);
                    ++s->stats.rejected;
                    ++s->stats.misses;
                    return NULL;
                }
            }
            ++s->stats.file_hits;
        } else {
            ++s->stats.ram_hits;
        }
        for (uint64_t i = 0; i < e->pages; ++i) pc_touch(s, e->part[i]);
        *borrowed = base;
        *s->tier = direct;
        s->stats.reused_tokens += e->count;
        e->last = ++s->clock;
        return r;
    }
    uint8_t *dst = stage;
    if (!dst) {
        r->size = sizeof(*r) + e->count * 4 + e->bytes;
        copy(r->magic, "CTXASM01", 8);
        copy(r->domain, s->domain, sizeof(r->domain));
        r->reserved = 0;
        copy(r->ids, tokens(e), e->count * 4);
        dst = (uint8_t *)r + sizeof(*r) + e->count * 4;
    }
    uint64_t epoch = ++s->clock;
    unsigned sources = 0;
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
        } else {
            uint64_t n = stage && !s->device && p->stored ? read_run(s, e, i, epoch) : 1;
            if (pc_read_run(s, p, n, dst)) {
                ++s->stats.rejected;
                ++s->stats.misses;
                return NULL;
            }
            sources |= 1u << CC_FILE;
            for (uint64_t j = 1; j < n; ++j) {
                p[j].seen = epoch;
                p[j].read_index = i + j;
            }
            dst += (n - 1) * s->options.page_bytes + p[n - 1].bytes;
            p->seen = epoch;
            p->read_index = i;
            i += n - 1;
            continue;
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

static Record *lookup(Store *s, const uint32_t *ids, uint64_t count, unsigned mode,
                      const void **borrowed) {
    return lookup_into(s, ids, count, mode, borrowed, NULL, 0);
}

/* Private, disposable staging only. A rejected later page can leave a prefix in stage. */
__attribute__((visibility("hidden")))
cc_result pc_stage(cc_cache *cache, const uint32_t *ids, uint64_t count,
                   uint8_t *stage, uint64_t capacity, int exact, const void **audit) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (audit) *audit = NULL;
    if (!s) return (cc_result){0, 0};
    *s->tier = CC_MISS;
    if (!ids || !count || count > CC_MAX_TOKENS || !stage) return (cc_result){0, 0};

    const void *view = NULL;
    Record *r = lookup_into(s, ids, count, exact ? 3 : 2, &view, stage, capacity);
    if (!r) return (cc_result){0, 0};
    if (r == s->imported) view = (const uint8_t *)r + sizeof(*r) + 4 * r->count;
    if (view) copy(stage, view, r->bytes);
    if (audit) {
        if (!view) {
            uint8_t *snapshot = (uint8_t *)(r + 1);
            copy(snapshot, stage, r->bytes);
            view = snapshot;
        }
        *audit = view;
    }
    return (cc_result){r->count, r->bytes};
}

/* Resolve like a borrow. A contiguous RAM span is already complete.
   For a file/device hit lookup must still verify every page before any
   caller bytes change, including on a short destination. */
static cc_result match(Store *s, const uint32_t *ids, uint64_t count,
                       void *out, uint64_t capacity) {
    const void *view = NULL;
    *s->tier = CC_MISS;
    Record *r = lookup(s, ids, count, 2, &view);
    if (!r || r->bytes > capacity) {
        *s->tier = CC_MISS;
        return (cc_result){0, 0};
    }
    if (!view) view = (const uint8_t *)r + sizeof(*r) + 4 * r->count;
    copy(out, view, r->bytes);
    return (cc_result){r->count, r->bytes};
}

static uint64_t arena_pages(Store *s) {
    return s->capacity > s->file_extents ? s->capacity : s->file_extents;
}

static void close_store(Store *s) {
    pc_detach(s);
    pc_close_device(s);
    release(s->entries, table_size(s));
    release(s->pages, arena_pages(s) * sizeof(Page));
    release(s->arena, arena_pages(s) * s->options.page_bytes);
    release(s->index, s->buckets * sizeof(Page *));
    release(s, sizeof(*s));
}

static const Methods methods = {
    .close = close_store, .save = save, .lookup = lookup, .bind = pc_bind,
    .flush = flush_store, .submit = pc_submit, .complete = pc_complete, .prefetch = pc_hint,
    .put = put, .match = match,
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
    uint64_t spare = BATCH_BYTES / opts->page_bytes;
    s->legacy_extents = disk + max_record;
    s->file_extents = s->legacy_extents + (disk < spare ? disk : spare);
    s->buckets = 256;
    while (s->buckets < s->capacity && s->buckets < 1048576) s->buckets *= 2;
    s->entries = reserve(table_size(s));
    if (s->entries) {
        for (size_t off = table_size(s); off > opts->slots * sizeof(Entry *); off -= SMALL_ENTRY) {
            Entry *e = (Entry *)((uint8_t *)s->entries + off - SMALL_ENTRY);
            e->next_free = s->free_entries;
            s->free_entries = e;
        }
    }
    s->pages = reserve(arena_pages(s) * sizeof(Page));
    /* File offsets index this sparse mapping even for nonresident pages.
       Avoid charging the whole disk tier against host commit on Linux. */
    s->arena = reserve_mapping(arena_pages(s) * opts->page_bytes,
                               disk > budget ? MAP_NORESERVE : 0);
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
    copy(out, &s->stats, sizeof(*out));
    out->shared_pages = out->references - out->unique_pages;
    return 0;
}

PUBLIC int64_t cc_key_size(cc_cache *cache, cc_span key) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !key.ids || !key.count || key.count > CC_MAX_TOKENS) return -EINVAL;
    Entry *e = pc_best(s, key.ids, key.count);
    return e && e->count == key.count ? (int64_t)e->bytes : 0;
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
