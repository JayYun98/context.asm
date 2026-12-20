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

static uint64_t add_cost(uint64_t sum, uint64_t price, uint64_t count) {
    if (count && price > (UINT64_MAX - sum) / count) return UINT64_MAX;
    return sum + price * count;
}

PUBLIC int64_t cc_tier_plan(cc_cache *cache, cc_span key, cc_tier_estimate *out) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !out || !key.ids || !key.count || key.count > CC_MAX_TOKENS) return -EINVAL;
    pc_progress(s, 0);
    *out = (cc_tier_estimate){.recompute = add_cost(0, s->costs.token, key.count)};
    Record *r = s->imported;
    if (r && r->count == key.count && equal(r->ids, key.ids, key.count * 4)) {
        out->ram_pages = pages_for(s, r->bytes);
    } else {
        Entry *e = pc_best(s, key.ids, key.count);
        if (!e || e->count != key.count) return CC_RECOMPUTE;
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
    uint64_t cost = add_cost(0, s->costs.ram, out->ram_pages);
    cost = add_cost(cost, s->costs.device, out->device_pages);
    out->restore = add_cost(cost, s->costs.file, out->file_pages);
    return !s->costs.token || out->restore <= out->recompute ? CC_RESTORE : CC_RECOMPUTE;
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
