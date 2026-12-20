#include "device.h"

static uint8_t *buffer(Device *d, Transfer *t) {
    return (uint8_t *)d->async.staging + (t - d->lanes) * d->async.page_bytes;
}

static Transfer *find(Device *d, cc_ticket ticket) {
    if (d)
        for (uint64_t i = 0; i < d->async.depth; ++i)
            if (d->lanes[i].ticket == ticket && (ticket || !d->lanes[i].slot))
                return &d->lanes[i];
    return NULL;
}

int pc_queue(Store *s, Entry *e, Page *p, unsigned op, const void *src, cc_ticket *ticket) {
    Device *d = s->device;
    if (!d || !d->lanes) return -ENODEV;
    if (p->transfer) return -EBUSY;
    if (op == CC_DOWNLOAD && !p->device_slot) return -ENOENT;
    if (op == CC_UPLOAD && p->device_slot) return -EALREADY;
    Transfer *t = find(d, 0);
    if (!t) return -EAGAIN;
    uint32_t slot;
    if (op == CC_UPLOAD) {
        if (src || p->resident) copy(buffer(d, t), src ? src : body(s, p), p->bytes);
        else {
            int rc = pc_read_page(s, p, buffer(d, t));
            if (rc) return rc;
        }
        slot = pc_claim_slot(s, ticket ? NULL : p);
        if (!slot) return -ENOSPC;
    } else {
        slot = pc_unlink_slot(s, p);
    }
    uint64_t off = (slot - 1) * s->options.page_bytes;
    if (d->async.start(d->async.user, t - d->lanes, op, off, p->bytes)) {
        if (op == CC_DOWNLOAD) pc_attach_slot(s, p, slot);
        else pc_release_slot(s, slot);
        ++s->stats.device_errors;
        return -EIO;
    }
    *t = (Transfer){.page = p, .entry = e, .slot = slot, .op = op};
    if (ticket) {
        do { ++s->next_ticket; } while (!s->next_ticket || find(d, s->next_ticket));
        *ticket = t->ticket = s->next_ticket;
    }
    ++d->active;
    p->transfer = t;
    return 0;
}

static int finish(Store *s, Transfer *t, int wait, void *out, uint64_t capacity) {
    Device *d = s->device;
    int64_t rc = d->async.fence(d->async.user, t - d->lanes, wait);
    if (!wait && rc == -EAGAIN) return -EAGAIN;
    Page *p = t->page;
    uint8_t *data = buffer(d, t);
    int result = t->discard;
    if (p) p->transfer = NULL;
    if (result) {
        ++s->stats.discarded;
    } else if (rc || (t->op == CC_DOWNLOAD && pc_hash(data, p->bytes) != p->hash)) {
        ++s->stats.device_errors;
        result = rc ? -EIO : -EBADMSG;
    } else {
        pc_attach_slot(s, p, t->slot);
        result = p->bytes;
        if (t->op == CC_UPLOAD) {
            ++s->stats.uploads;
            s->stats.uploaded_bytes += p->bytes;
        } else {
            ++s->stats.downloads;
            s->stats.downloaded_bytes += p->bytes;
            if (out) {
                if (capacity < p->bytes) result = -ENOBUFS;
                else copy(out, data, p->bytes);
            } else if (s->stats.ram_limit >= s->options.page_bytes +
                       (s->imported ? s->imported->size : 0)) {
                if (!p->resident) copy(body(s, p), data, p->bytes);
                pc_touch(s, p);
                pc_trim(s);
            }
        }
    }
    if (result < 0 && result != -ENOBUFS) pc_release_slot(s, t->slot);
    *t = (Transfer){0};
    --d->active;
    return result;
}

int pc_download(Store *s, Page *p, void *dst) {
    if (pc_queue(s, NULL, p, CC_DOWNLOAD, NULL, NULL)) return 0;
    return finish(s, p->transfer, 1, dst, p->bytes) > 0;
}

void pc_stale_entry(Store *s, Entry *e) {
    Device *d = s->device;
    if (!d || !d->active) return;
    for (uint64_t i = 0; i < d->async.depth; ++i) {
        Transfer *t = d->lanes + i;
        if (t->entry != e) continue;
        t->page->transfer = NULL;
        t->page = NULL;
        t->entry = NULL;
        if (!t->discard) t->discard = -ESTALE;
    }
}

void pc_drain(Store *s) {
    Device *d = s->device;
    if (!d) return;
    for (uint64_t i = 0; i < d->async.depth; ++i) {
        Transfer *t = d->lanes + i;
        if (!t->slot) continue;
        t->discard = -ECANCELED;
        finish(s, t, 1, NULL, 0);
    }
}

int pc_progress(Store *s, int wait) {
    Device *d = s->device;
    if (!d || !d->active) return 0;
    int remaining = 0;
    for (uint64_t i = 0; i < d->async.depth; ++i) {
        Transfer *t = d->lanes + i;
        if (t->slot && !t->ticket && finish(s, t, wait, NULL, 0) == -EAGAIN)
            ++remaining;
    }
    return remaining;
}

PUBLIC int64_t cc_tier_progress(cc_cache *cache, uint64_t wait) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    return s ? pc_progress(s, !!wait) : -EINVAL;
}

PUBLIC int64_t cc_transfer_submit(cc_cache *cache, cc_span key, uint64_t index,
                                  uint64_t op, cc_ticket *ticket) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !ticket || !key.ids || !key.count || key.count > CC_MAX_TOKENS ||
        (op != CC_UPLOAD && op != CC_DOWNLOAD)) return -EINVAL;
    if (s->imported && key.count == s->imported->count &&
        equal(key.ids, s->imported->ids, key.count * 4)) return -ESTALE;
    Entry *e = pc_best(s, key.ids, key.count);
    if (!e || e->count != key.count || index >= e->pages) return -ENOENT;
    return pc_queue(s, e, e->part[index], op, NULL, ticket);
}

PUBLIC int64_t cc_transfer_cancel(cc_cache *cache, cc_ticket ticket) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !ticket) return -EINVAL;
    Transfer *t = find(s->device, ticket);
    if (!t) return -ENOENT;
    if (!t->discard) t->discard = -ECANCELED;
    return 0;
}

PUBLIC int64_t cc_transfer_complete(cc_cache *cache, cc_ticket ticket, uint64_t wait,
                                    void *out, uint64_t capacity) {
    Store *s = cache ? cc_backend_get(cache) : NULL;
    if (!s || !ticket) return -EINVAL;
    Transfer *t = find(s->device, ticket);
    return t ? finish(s, t, !!wait, out, capacity) : -ENOENT;
}
