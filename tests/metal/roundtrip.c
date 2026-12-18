// Linux half of the Metal replay. The parent runs the real llama.cpp
// processes and supplies exactly one v1 output of a cold capture.
#define _GNU_SOURCE
#include "paged.h"
#include <assert.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int request(uint64_t op, uint64_t offset, uint64_t n, const void *data) {
    const uint64_t frame[] = {op, offset, n};
    return fwrite(frame, sizeof frame, 1, stdout) == 1 &&
           (!data || fwrite(data, n, 1, stdout) == 1) && !fflush(stdout) && getchar() == 'K';
}

static int64_t upload(void *user, uint64_t offset, const void *src, uint64_t n) {
    (void)user;
    return request(1, offset, n, src) ? 0 : -1;
}

static int64_t download(void *user, void *dst, uint64_t offset, uint64_t n) {
    (void)user;
    return request(2, offset, n, NULL) && fread(dst, n, 1, stdin) == 1 ? 0 : -1;
}

int main(int argc, char **argv) {
    assert(argc == 4);
    const size_t limit = 128u << 20;
    FILE *input = fopen(argv[1], "rb");
    assert(input && !fseek(input, 0, SEEK_END));
    size_t len = ftell(input);
    assert(len >= CC_HEADER_BYTES && len <= limit && !fseek(input, 0, SEEK_SET));
    uint8_t *src = malloc(len), *dst = malloc(len);
    assert(src && dst && fread(src, len, 1, input) == 1 && !fclose(input));
    cc_options options = {1, limit, 65536, limit, limit, CC_IO_AUTO};
    cc_device metal = {NULL, upload, download, limit, 2};
    int fd = open(argv[2], O_DIRECTORY | O_RDONLY);
    cc_cache *c = cc_create_paged(&options, src + 32);
    assert(fd >= 0 && c && cc_bind(c, fd, 1) && cc_import(c, src, len));
    uint64_t count;
    memcpy(&count, src + 16, sizeof count);
    const uint32_t *ids = (const uint32_t *)(src + CC_HEADER_BYTES);
    assert(!cc_flush(c, ids, count) && !cc_destroy(c));
    c = cc_create_paged(&options, src + 32);
    assert(c && cc_bind(c, fd, 1) && !cc_set_device(c, &metal));
    int expected[] = {CC_FILE, CC_RAM, CC_DEVICE};
    for (int i = 0; i < 3; ++i) {
        memset(dst, 0, len);
        cc_result r = cc_export(c, ids, count, dst, len);
        assert((int)cc_tier(c) == expected[i] && r.bytes == len && r.tokens == count);
        assert(!memcmp(dst, src, len));
    }
    cc_metrics m;
    assert(!cc_metrics_read(c, &m) && !m.device_errors && m.device_hits == 1);
    fprintf(stderr, "file -> RAM -> Metal: %" PRIu64 " uploads (%" PRIu64
            " B), %" PRIu64 " downloads (%" PRIu64 " B), %zu byte v1 record equal\n",
            m.uploads, m.uploaded_bytes, m.downloads, m.downloaded_bytes, len);
    FILE *output = fopen(argv[3], "wbx");
    assert(output && fwrite(dst, len, 1, output) == 1 && !fclose(output));
    free(src);
    free(dst);
    assert(!cc_destroy(c) && !close(fd));
}
