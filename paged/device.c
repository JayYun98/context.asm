#include "device.h"

static void unlink_device(Device *d, Page *p) {
    if (p->hotter) p->hotter->cooler = p->cooler;
    else d->newest = p->cooler;
    if (p->cooler) p->cooler->hotter = p->hotter;
    else d->oldest = p->hotter;
    p->cooler = p->hotter = NULL;
}

static void warm(Device *d, Page *p) {
    p->cooler = d->newest;
    if (d->newest) d->newest->hotter = p;
    else d->oldest = p;
    d->newest = p;
}

uint32_t pc_unlink_slot(Store *s, Page *p) {
    uint32_t slot = p->device_slot;
    unlink_device(s->device, p);
    p->device_slot = 0;
    return slot;
}

void pc_attach_slot(Store *s, Page *p, uint32_t slot) {
    p->device_slot = slot;
    warm(s->device, p);
}

void pc_release_slot(Store *s, uint32_t slot) {
    Device *d = s->device;
    d->unused[d->available++] = slot;
    s->stats.device_bytes -= s->options.page_bytes;
}

void pc_forget_device(Store *s, Page *p) {
    if (!p->device_slot) return;
    pc_release_slot(s, pc_unlink_slot(s, p));
    p->hits = 0;
}

static void evict_device(Store *s) {
    pc_forget_device(s, s->device->oldest);
    ++s->stats.device_evictions;
}

void pc_trim_device(Store *s) {
    while (s->stats.device_bytes > s->stats.device_limit) {
        Page *p = s->device->oldest;
        if (!p->resident && s->stats.ram_limit - s->stats.ram_bytes >= s->options.page_bytes &&
            pc_device_read(s, p, s->scratch)) {
            copy(body(s, p), s->scratch, p->bytes);
            pc_touch(s, p);
        }
        pc_forget_device(s, p);
        ++s->stats.device_evictions;
    }
}

uint32_t pc_claim_slot(Store *s, Page *p) {
    Device *d = s->device;
    if (s->stats.device_bytes == s->stats.device_limit) {
        if (!d->oldest) return 0;
        if (p && s->costs.token && d->oldest->hits > p->hits) {
            d->oldest->hits /= 2;
            return 0;
        }
        evict_device(s);
    }
    s->stats.device_bytes += s->options.page_bytes;
    return d->available ? d->unused[--d->available] : ++d->next;
}

static size_t device_size(uint32_t count) {
    return sizeof(Device) + count * sizeof(uint32_t);
}

void pc_close_device(Store *s) {
    if (!s->device) return;
    pc_drain(s);
    while (s->device->oldest) pc_forget_device(s, s->device->oldest);
    release(s->device->lanes, s->device->async.depth * sizeof(Transfer));
    release(s->device, device_size(s->device->count));
    s->device = NULL;
}

static int setup_device(Store *, const cc_device *, const cc_async_device *);

PUBLIC int64_t cc_set_device(cc_cache *cache, const cc_device *api) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    return setup_device(s, api, NULL);
}

PUBLIC int64_t cc_set_async_device(cc_cache *cache, const cc_async_device *api) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    return setup_device(s, NULL, api);
}

static int setup_device(Store *s, const cc_device *api, const cc_async_device *async) {
    if (!s) return -EINVAL;
    if (s->readonly) return -EROFS;
    Device *d = NULL;
    if (api || async) {
        uint64_t count = (api ? api->capacity : async->capacity) / s->options.page_bytes;
        uint64_t threshold = api ? api->promote_after : async->promote_after;
        if (!count || count > UINT32_MAX || !threshold || threshold > UINT32_MAX ||
            (api && (!api->upload || !api->download)) ||
            (async && (!async->start || !async->fence || !async->staging ||
                       async->page_bytes != s->options.page_bytes ||
                       !async->depth || async->depth > 1024))) return -EINVAL;
        if (count > s->capacity) count = s->capacity;
        d = reserve(device_size(count));
        if (!d) return -ENOMEM;
        if (api) d->api = *api;
        else {
            d->async = *async;
            d->lanes = reserve(async->depth * sizeof(Transfer));
            if (!d->lanes) {
                release(d, device_size(count));
                return -ENOMEM;
            }
        }
        d->count = count;
    }
    if (s->device) {
        pc_close_device(s);
        for (unsigned i = 0; i < s->options.slots; ++i) {
            Entry *e = s->entries[i];
            if (e)
                for (uint64_t j = 0; j < e->pages; ++j) e->part[j]->hits = 0;
        }
    }
    s->device = d;
    s->stats.device_limit = d ? d->count * s->options.page_bytes : 0;
    return 0;
}

int pc_device_read(Store *s, Page *p, void *dst) {
    if (pc_source(s, p) != CC_DEVICE) return 0;
    Device *d = s->device;
    if (d->lanes) return pc_download(s, p, dst);
    uint64_t off = (p->device_slot - 1) * s->options.page_bytes;
    int64_t rc = d->api.download(d->api.user, dst, off, p->bytes);
    if (rc || pc_hash(dst, p->bytes) != p->hash) {
        ++s->stats.device_errors;
        pc_forget_device(s, p);
        return 0;
    }
    ++s->stats.downloads;
    s->stats.downloaded_bytes += p->bytes;
    unlink_device(d, p);
    warm(d, p);
    return 1;
}

void pc_promote(Store *s, Entry *e, const uint8_t *state) {
    if (!s->device) return;
    Device *d = s->device;
    uint64_t epoch = ++s->clock;
    unsigned eligible = 0;
    for (uint64_t i = 0; i < e->pages; ++i) {
        Page *p = e->part[i];
        if (p->seen == epoch) continue;
        p->seen = epoch;
        if (p->hits < UINT32_MAX) ++p->hits;
        if (eligible++ >= s->stats.device_limit / s->options.page_bytes) continue;
        if (p->device_slot || p->transfer) continue;
        if (s->costs.token && s->costs.device >= (p->resident ? s->costs.ram : s->costs.file))
            continue;
        const uint8_t *src = state + i * s->options.page_bytes;
        if (d->lanes) {
            if (p->hits >= d->async.promote_after)
                pc_queue(s, e, p, CC_UPLOAD, src, NULL);
            continue;
        }
        if (p->hits < d->api.promote_after) continue;
        unsigned slot = pc_claim_slot(s, p);
        if (!slot) continue;
        uint64_t off = (slot - 1) * s->options.page_bytes;
        if (d->api.upload(d->api.user, off, src, p->bytes)) {
            pc_release_slot(s, slot);
            ++s->stats.device_errors;
            continue;
        }
        pc_attach_slot(s, p, slot);
        ++s->stats.uploads;
        s->stats.uploaded_bytes += p->bytes;
    }
}
