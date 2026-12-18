#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { P = 4096 };
struct memory {
    unsigned char data[P * 2];
    int fail_read, fail_write, corrupt;
};

static int64_t upload(void *user, uint64_t off, const void *src, uint64_t n) {
    struct memory *m = user;
    assert(off % P == 0 && n <= P && off + n <= sizeof(m->data));
    if (m->fail_write) return -EIO;
    memcpy(m->data + off, src, n);
    return 0;
}

static int64_t download(void *user, void *dst, uint64_t off, uint64_t n) {
    struct memory *m = user;
    assert(off % P == 0 && n <= P && off + n <= sizeof(m->data));
    if (m->fail_read) return -EIO;
    memcpy(dst, m->data + off, n);
    if (m->corrupt) *(unsigned char *)dst ^= 3;
    return 0;
}

static cc_metrics metrics(cc_cache *cache) {
    cc_metrics m;
    assert(!cc_metrics_read(cache, &m));
    assert(m.ram_bytes <= m.ram_limit && m.storage_bytes <= m.storage_limit &&
           m.device_bytes <= m.device_limit);
    return m;
}

static void restore(cc_cache *c, uint32_t id, const void *want, size_t n, unsigned tier) {
    const void *got;
    cc_result r = cc_borrow(c, &id, 1, &got);
    assert(r.tokens == 1 && r.bytes == n && cc_tier(c) == tier);
    assert(!memcmp(got, want, n));
    metrics(c);
}

int main(void) {
    char folder[] = "/tmp/pager-device-XXXXXX";
    assert(mkdtemp(folder));
    int dir = open(folder, O_RDONLY | O_DIRECTORY);
    assert(dir >= 0);
    struct memory mock = {0};
    cc_device device = {&mock, upload, download, sizeof(mock.data), 2};
    cc_options options = {8, 4*P, P, P, 8*P, CC_IO_AUTO};
    uint8_t domain[32] = {42};
    cc_cache *c = cc_create_paged(&options, domain);
    assert(c && cc_bind(c, dir, options.slots) && !cc_set_device(c, &device));
    uint8_t triple[3*P];
    memset(triple, 'a', 2*P);
    memset(triple + 2*P, 'b', P);
    uint32_t first = 1, second = 2, third = 3;
    assert(cc_put(c, &first, 1, triple, sizeof triple));
    restore(c, first, triple, sizeof triple, CC_MIXED);
    assert(metrics(c).uploads == 0); /* two identical pages count as one request */
    restore(c, first, triple, sizeof triple, CC_MIXED);
    assert(metrics(c).uploads == 2 && metrics(c).uploaded_bytes == 2*P);
    restore(c, first, triple, sizeof triple, CC_DEVICE);
    assert(metrics(c).device_hits == 1 && metrics(c).downloaded_bytes == 2*P);
    assert(metrics(c).downloads == 2); /* assemble repeated pages once */
    assert(cc_put(c, &second, 1, "cat", 3));
    restore(c, second, "cat", 3, CC_RAM);
    restore(c, second, "cat", 3, CC_RAM);
    assert(metrics(c).device_evictions == 1);
    restore(c, second, "cat", 3, CC_DEVICE);
    restore(c, first, triple, sizeof triple, CC_MIXED);
    mock.corrupt = 1;
    restore(c, second, "cat", 3, CC_FILE);
    assert(metrics(c).device_errors == 1);
    mock.corrupt = 0;
    mock.fail_write = 1;
    restore(c, second, "cat", 3, CC_RAM);
    assert(metrics(c).device_errors == 2);
    mock.fail_write = 0;
    restore(c, second, "cat", 3, CC_RAM);
    mock.fail_read = 1;
    restore(c, second, "cat", 3, CC_RAM);
    assert(metrics(c).device_errors == 3);
    mock.fail_read = 0;
    device.capacity = P - 1;
    assert(cc_set_device(c, &device) == -EINVAL && metrics(c).device_limit == 2*P);
    device.capacity = P;
    device.promote_after = 1;
    assert(!cc_set_device(c, &device) && !metrics(c).device_bytes);
    assert(cc_put(c, &third, 1, triple, sizeof triple));
    restore(c, third, triple, sizeof triple, CC_MIXED);
    uint64_t writes = metrics(c).uploads;
    restore(c, third, triple, sizeof triple, CC_MIXED);
    assert(metrics(c).uploads == writes && metrics(c).device_bytes == P);
    assert(!cc_set_device(c, NULL));
    assert(!metrics(c).device_limit && !metrics(c).device_bytes);
    assert(!cc_destroy(c));

    options.ram_bytes = 0;
    c = cc_create_paged(&options, domain);
    assert(c && cc_bind(c, dir, options.slots) && !cc_set_device(c, &device));
    restore(c, second, "cat", 3, CC_FILE);
    restore(c, second, "cat", 3, CC_DEVICE);
    mock.corrupt = 1;
    restore(c, second, "cat", 3, CC_FILE);
    assert(!metrics(c).ram_bytes && metrics(c).read_bytes == 6);
    assert(!cc_destroy(c));
    assert(!unlinkat(dir, "ctx.index", 0) && !unlinkat(dir, "ctx.pages", 0));
    assert(!close(dir) && !rmdir(folder));
    puts("paged device: LRU, repeated pages, short tail, damaged reads, failed copies and file fallback OK");
}
