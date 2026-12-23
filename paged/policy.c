#include "device.h"

static uint64_t clamp(uint64_t bytes, uint64_t ceiling, uint64_t unit) {
    return bytes > ceiling ? ceiling : bytes / unit * unit;
}

PUBLIC int64_t cc_tier_limits(cc_cache *cache, uint64_t ram, uint64_t device, uint64_t storage) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s) return -EINVAL;
    if (s->readonly) return -EROFS;
    uint64_t unit = s->options.page_bytes;
    Device *d = s->device;
    device = clamp(device, d ? d->count * unit : 0, unit);
    if (d && device < d->active * unit) return -EBUSY;
    int rc = pc_rebudget(s, clamp(ram, s->ram_ceiling, unit),
                         clamp(storage, s->storage_ceiling, unit));
    if (rc) return rc;
    s->stats.device_limit = device;
    pc_trim_device(s);
    return 0;
}

PUBLIC int64_t cc_tier_set_costs(cc_cache *cache, const cc_tier_costs *costs) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || (costs && !costs->token)) return -EINVAL;
    s->costs = costs ? *costs : (cc_tier_costs){0};
    return 0;
}

int pc_source(Store *s, Page *p) {
    if (p->device_slot && (!s->costs.token ||
        (p->resident ? s->costs.device < s->costs.ram : s->costs.device <= s->costs.file)))
        return CC_DEVICE;
    return p->resident ? CC_RAM : CC_FILE;
}

static void count_pages(Store *s, Entry *e, cc_tier_estimate *out) {
    uint64_t epoch = ++s->clock;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (p->seen == epoch) continue;
        p->seen = epoch;
        switch (pc_source(s, p)) {
        case CC_DEVICE: ++out->device_pages; break;
        case CC_RAM: ++out->ram_pages; break;
        case CC_FILE: ++out->file_pages; break;
        }
    }
}

/* Price before narrowing: two paths can exceed the public 64-bit range. */
typedef unsigned __int128 Cost;

static uint64_t capped(Cost n) {
    return n > UINT64_MAX ? UINT64_MAX : (uint64_t)n;
}

static Cost restore_price(Store *s, const cc_tier_estimate *pages) {
    return (Cost)s->costs.ram * pages->ram_pages +
           (Cost)s->costs.device * pages->device_pages +
           (Cost)s->costs.file * pages->file_pages;
}

PUBLIC int64_t cc_tier_plan(cc_cache *cache, cc_span key, cc_tier_estimate *out) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !out || !key.ids || !key.count || key.count > CC_MAX_TOKENS) return -EINVAL;
    pc_progress(s, 0);
    *out = (cc_tier_estimate){.recompute = capped((Cost)s->costs.token * key.count)};
    Record *r = s->imported;
    if (r && r->count == key.count && equal(r->ids, key.ids, key.count * 4)) {
        out->ram_pages = pages_for(s, r->bytes);
    } else {
        Entry *e = pc_best(s, key.ids, key.count);
        if (!e || e->count != key.count) return CC_RECOMPUTE;
        count_pages(s, e, out);
    }
    out->restore = capped(restore_price(s, out));
    return !s->costs.token || out->restore <= out->recompute ? CC_RESTORE : CC_RECOMPUTE;
}

PUBLIC int64_t cc_tier_plan_prefix(cc_cache *cache, cc_span prompt, uint64_t limit,
                                   uint64_t alignment, cc_prefix_plan *out) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !out || !prompt.ids || !prompt.count || prompt.count > CC_MAX_TOKENS ||
        limit > prompt.count || !alignment || !s->costs.token) return -EINVAL;
    pc_progress(s, 0);
    Cost best = (Cost)prompt.count * s->costs.token;
    *out = (cc_prefix_plan){.total = capped(best), .cold = capped(best)};
    Record *r = s->imported;
    if (r && (r->count > limit || r->count % alignment ||
              !equal(r->ids, prompt.ids, r->count * 4))) r = NULL;

    /* A pending peer import shadows the committed entry of the same length. */
    for (uint64_t i = 0; i < s->options.slots + (r != NULL); ++i) {
        uint64_t count;
        cc_tier_estimate pages = {0};
        if (i == s->options.slots) {
            count = r->count;
            pages.ram_pages = pages_for(s, r->bytes);
        } else {
            Entry *e = s->entries[i];
            if (!e || e->count > limit || e->count % alignment ||
                (r && r->count == e->count) || !equal(tokens(e), prompt.ids, 4 * e->count))
                continue;
            count = e->count;
            count_pages(s, e, &pages);
        }
        Cost restore = restore_price(s, &pages);
        Cost total = restore + (Cost)(prompt.count - count) * s->costs.token;
        if (total < best || (total == best && out->tokens && count > out->tokens)) {
            best = total;
            out->tokens = count;
            out->total = capped(total);
            out->restore = capped(restore);
        }
    }
    return out->tokens ? CC_RESTORE : CC_RECOMPUTE;
}

PUBLIC int64_t cc_tier_borrow_exact(cc_cache *cache, cc_span key, const void **payload,
                                    uint64_t *bytes) {
    if (!payload || !bytes) return -EINVAL;
    *payload = NULL;
    *bytes = 0;
    cc_tier_estimate plan;
    int64_t rc = cc_tier_plan(cache, key, &plan);
    if (rc != CC_RESTORE) return rc;
    cc_result result = cc_borrow_exact(cache, key.ids, key.count, payload);
    *bytes = result.bytes;
    return result.tokens ? CC_RESTORE : CC_RECOMPUTE;
}

PUBLIC int64_t cc_tier_prefetch(cc_cache *cache, cc_span key) {
    cc_tier_estimate plan;
    int64_t rc = cc_tier_plan(cache, key, &plan);
    if (rc != CC_RESTORE) return rc;
    Store *s = cc_backend_get(cache);
    if (plan.file_pages) {
        if (cc_submit_exact(cache, key.ids, key.count)) return CC_PREFETCH_FILE;
        return pc_hint(s, key.ids, key.count) ? CC_PREFETCH_HINT : 0;
    }
    if (!plan.device_pages || !s->device->lanes ||
        (s->costs.token && s->costs.device <= s->costs.ram)) return 0;
    Entry *e = pc_best(s, key.ids, key.count);
    uint64_t staged = s->imported ? s->imported->size : 0;
    uint64_t room = (s->stats.ram_limit - staged) / s->options.page_bytes;
    uint64_t queued = 0;
    for (uint64_t i = 0; i < e->pages && queued < room; ++i) {
        Page *p = e->part[i];
        if (p->resident || !p->device_slot) continue;
        int status = pc_queue(s, e, p, CC_DOWNLOAD, NULL, NULL);
        if (status == -EAGAIN) break;
        if (!status) ++queued;
    }
    return queued ? CC_PREFETCH_DEVICE : 0;
}
