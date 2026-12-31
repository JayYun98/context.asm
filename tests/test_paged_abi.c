#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

_Static_assert(CC_ABI_VERSION == 1 && CC_PAGED_ABI_VERSION == 1 && CC_RECORD_VERSION == 1,
               "v1 consumer");

#define LAYOUT(type, bytes) \
    _Static_assert(sizeof(type) == (bytes) && _Alignof(type) == 8, #type " layout")
#define FIELD(type, member, pos, width) \
    _Static_assert(offsetof(type, member) == (pos) && sizeof(((type *)0)->member) == (width), \
                   #type "." #member " layout")

LAYOUT(cc_result, 16);
FIELD(cc_result, tokens, 0, 8);
FIELD(cc_result, bytes, 8, 8);

LAYOUT(cc_span, 16);
FIELD(cc_span, ids, 0, 8);
FIELD(cc_span, count, 8, 8);

LAYOUT(cc_options, 48);
FIELD(cc_options, slots, 0, 8);
FIELD(cc_options, record_limit, 8, 8);
FIELD(cc_options, page_bytes, 16, 8);
FIELD(cc_options, ram_bytes, 24, 8);
FIELD(cc_options, storage_bytes, 32, 8);
FIELD(cc_options, io, 40, 8);

LAYOUT(cc_put_item, 32);
FIELD(cc_put_item, key, 0, 16);
FIELD(cc_put_item, data, 16, 8);
FIELD(cc_put_item, bytes, 24, 8);

LAYOUT(cc_edit, 24);
FIELD(cc_edit, offset, 0, 8);
FIELD(cc_edit, bytes, 8, 8);
FIELD(cc_edit, data, 16, 8);

LAYOUT(cc_region, 40);
FIELD(cc_region, op, 0, 8);
FIELD(cc_region, parent_offset, 8, 8);
FIELD(cc_region, parent_bytes, 16, 8);
FIELD(cc_region, data, 24, 8);
FIELD(cc_region, bytes, 32, 8);

LAYOUT(cc_device, 40);
FIELD(cc_device, user, 0, 8);
FIELD(cc_device, upload, 8, 8);
FIELD(cc_device, download, 16, 8);
FIELD(cc_device, capacity, 24, 8);
FIELD(cc_device, promote_after, 32, 8);

LAYOUT(cc_async_device, 64);
FIELD(cc_async_device, user, 0, 8);
FIELD(cc_async_device, staging, 8, 8);
FIELD(cc_async_device, page_bytes, 16, 8);
FIELD(cc_async_device, capacity, 24, 8);
FIELD(cc_async_device, depth, 32, 8);
FIELD(cc_async_device, promote_after, 40, 8);
FIELD(cc_async_device, start, 48, 8);
FIELD(cc_async_device, fence, 56, 8);

LAYOUT(cc_tier_costs, 32);
FIELD(cc_tier_costs, ram, 0, 8);
FIELD(cc_tier_costs, device, 8, 8);
FIELD(cc_tier_costs, file, 16, 8);
FIELD(cc_tier_costs, token, 24, 8);

LAYOUT(cc_tier_estimate, 40);
FIELD(cc_tier_estimate, ram_pages, 0, 8);
FIELD(cc_tier_estimate, device_pages, 8, 8);
FIELD(cc_tier_estimate, file_pages, 16, 8);
FIELD(cc_tier_estimate, restore, 24, 8);
FIELD(cc_tier_estimate, recompute, 32, 8);

LAYOUT(cc_prefix_plan, 32);
FIELD(cc_prefix_plan, tokens, 0, 8);
FIELD(cc_prefix_plan, restore, 8, 8);
FIELD(cc_prefix_plan, total, 16, 8);
FIELD(cc_prefix_plan, cold, 24, 8);

LAYOUT(cc_catalog, 96);
FIELD(cc_catalog, options, 0, 48);
FIELD(cc_catalog, domain, 48, 32);
FIELD(cc_catalog, generation, 80, 8);
FIELD(cc_catalog, entries, 88, 8);

LAYOUT(cc_metrics, 272);
FIELD(cc_metrics, checkpoints, 0, 8);
FIELD(cc_metrics, logical_bytes, 8, 8);
FIELD(cc_metrics, references, 16, 8);
FIELD(cc_metrics, unique_pages, 24, 8);
FIELD(cc_metrics, ram_bytes, 32, 8);
FIELD(cc_metrics, storage_bytes, 40, 8);
FIELD(cc_metrics, device_bytes, 48, 8);
FIELD(cc_metrics, ram_limit, 56, 8);
FIELD(cc_metrics, storage_limit, 64, 8);
FIELD(cc_metrics, device_limit, 72, 8);
FIELD(cc_metrics, requests, 80, 8);
FIELD(cc_metrics, misses, 88, 8);
FIELD(cc_metrics, ram_hits, 96, 8);
FIELD(cc_metrics, file_hits, 104, 8);
FIELD(cc_metrics, device_hits, 112, 8);
FIELD(cc_metrics, mixed_hits, 120, 8);
FIELD(cc_metrics, reused_tokens, 128, 8);
FIELD(cc_metrics, captures, 136, 8);
FIELD(cc_metrics, forks, 144, 8);
FIELD(cc_metrics, shared_pages, 152, 8);
FIELD(cc_metrics, evictions, 160, 8);
FIELD(cc_metrics, read_bytes, 168, 8);
FIELD(cc_metrics, written_bytes, 176, 8);
FIELD(cc_metrics, uploads, 184, 8);
FIELD(cc_metrics, downloads, 192, 8);
FIELD(cc_metrics, rejected, 200, 8);
FIELD(cc_metrics, ring_reads, 208, 8);
FIELD(cc_metrics, worker_reads, 216, 8);
FIELD(cc_metrics, discarded, 224, 8);
FIELD(cc_metrics, ring_error, 232, 8);
FIELD(cc_metrics, device_errors, 240, 8);
FIELD(cc_metrics, device_evictions, 248, 8);
FIELD(cc_metrics, uploaded_bytes, 256, 8);
FIELD(cc_metrics, downloaded_bytes, 264, 8);

int main(void) {
    const cc_options opts = {4, 16384, 4096, 4096, 32768, CC_IO_WORKER};
    const uint8_t domain[CC_DOMAIN_BYTES] = {0x41, [31] = 0x97};
    const uint32_t ids[] = {17, 0, UINT32_MAX, 9};
    const uint8_t state[4099] = {1, [4095] = 2, [4096] = 3, [4098] = 4};
    const cc_put_item items[] = {
        {{ids, 2}, "a\0b", 3},
        {{ids, 3}, state, sizeof state},
    };
    assert(cc_abi_version() == 1 && cc_record_version() == 1 && cc_paged_abi_version() == 1);

    char path[] = "build/paged-abi-XXXXXX";
    assert(mkdtemp(path));
    int dir = open(path, O_RDONLY | O_DIRECTORY);
    assert(dir >= 0);
    cc_cache *writer = cc_create_paged(&opts, domain);
    assert(writer && cc_bind(writer, dir, opts.slots) && !cc_status(writer));
    assert(!cc_put_many(writer, items, 2) && !cc_status(writer));
    assert(!cc_destroy(writer));

    cc_catalog info;
    cc_cache *reader = NULL;
    assert(!cc_open_catalog(dir, &info, &reader) && reader);
    assert(info.generation == 1 && info.entries == 2);
    assert(!memcmp(info.domain, domain, sizeof domain));
    assert(info.options.slots == opts.slots && info.options.record_limit == opts.record_limit);
    assert(info.options.page_bytes == opts.page_bytes && !info.options.ram_bytes);
    assert(info.options.storage_bytes == opts.storage_bytes);

    assert(cc_key_size(reader, (cc_span){ids, 4}) == 0);
    for (size_t i = 0; i < 2; ++i) {
        cc_span key = items[i].key;
        assert(cc_key_size(reader, key) == (int64_t)items[i].bytes);
        const void *data = NULL;
        cc_result hit = cc_borrow_exact(reader, key.ids, key.count, &data);
        assert(hit.tokens == key.count && hit.bytes == items[i].bytes);
        assert(cc_tier(reader) == CC_FILE && data && !memcmp(data, items[i].data, hit.bytes));
    }
    cc_metrics metrics;
    assert(!cc_metrics_read(reader, &metrics));
    assert(metrics.checkpoints == 2 && metrics.logical_bytes == sizeof state + 3);
    assert(metrics.file_hits == 2 && !metrics.ram_bytes);
    assert(!cc_destroy(reader));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
    assert(!close(dir) && !rmdir(path));
    return 0;
}
