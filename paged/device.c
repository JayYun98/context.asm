#include "internal.h"

struct Device {
    cc_device api;
    Page *oldest, *newest;
    uint32_t count, next, available;
    uint32_t unused[];
};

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

void pc_forget_device(Store *s, Page *p) {
    if (!p->device_slot) return;
    Device *d = s->device;
    unlink_device(d, p);
    d->unused[d->available++] = p->device_slot;
    p->device_slot = 0;
    p->hits = 0;
    s->stats.device_bytes -= s->options.page_bytes;
}

static size_t device_size(uint32_t count) {
    return sizeof(Device) + count * sizeof(uint32_t);
}

void pc_close_device(Store *s) {
    if (!s->device) return;
    while (s->device->oldest) pc_forget_device(s, s->device->oldest);
    release(s->device, device_size(s->device->count));
    s->device = NULL;
}

PUBLIC int64_t cc_set_device(cc_cache *cache, const cc_device *api) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s) return -EINVAL;
    if (s->readonly) return -EROFS;
    Device *d = NULL;
    if (api) {
        uint64_t count = api->capacity / s->options.page_bytes;
        if (!api->upload || !api->download || !count || count > UINT32_MAX ||
            !api->promote_after || api->promote_after > UINT32_MAX) return -EINVAL;
        if (count > s->capacity) count = s->capacity;
        d = reserve(device_size(count));
        if (!d) return -ENOMEM;
        d->api = *api;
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
    if (!p->device_slot) return 0;
    Device *d = s->device;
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
    if (!p->resident && s->stats.ram_limit) copy(body(s, p), dst, p->bytes);
    if (p->resident || s->stats.ram_limit) pc_touch(s, p);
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
        /* A scan larger than the mirror must not evict its own head. */
        if (eligible++ >= d->count) continue;
        if (p->device_slot || p->hits < d->api.promote_after) continue;
        if (!d->available && d->next == d->count) {
            pc_forget_device(s, d->oldest);
            ++s->stats.device_evictions;
        }
        unsigned slot = d->available ? d->unused[--d->available] : ++d->next;
        uint64_t off = (slot - 1) * s->options.page_bytes;
        const uint8_t *src = state + i * s->options.page_bytes;
        if (d->api.upload(d->api.user, off, src, p->bytes)) {
            d->unused[d->available++] = slot;
            ++s->stats.device_errors;
            continue;
        }
        p->device_slot = slot;
        warm(d, p);
        ++s->stats.uploads;
        s->stats.uploaded_bytes += p->bytes;
        s->stats.device_bytes += s->options.page_bytes;
    }
}
