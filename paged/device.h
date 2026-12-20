#ifndef CC_PAGED_DEVICE_H
#define CC_PAGED_DEVICE_H

#include "internal.h"

struct Transfer {
    Page *page;
    Entry *entry;
    cc_ticket ticket;
    uint32_t slot, op;
    int discard;
};

struct Device {
    cc_device api;
    cc_async_device async;
    Transfer *lanes;
    Page *oldest, *newest;
    uint32_t count, next, available;
    uint32_t active;
    uint32_t unused[];
};

uint32_t pc_claim_slot(Store *, Page *);
void pc_release_slot(Store *, uint32_t);
void pc_attach_slot(Store *, Page *, uint32_t);
uint32_t pc_unlink_slot(Store *, Page *);
void pc_trim_device(Store *);
int pc_queue(Store *, Entry *, Page *, unsigned op, const void *src, cc_ticket *);
int pc_download(Store *, Page *, void *);
int pc_progress(Store *, int wait);
int pc_source(Store *, Page *);

#endif
