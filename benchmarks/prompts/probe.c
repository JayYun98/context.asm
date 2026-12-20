/* Diagnostic build only. Linker wraps keep clocks out of the measured runner. */
#define _GNU_SOURCE
#include "llama.h"
#include "paged/internal.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <time.h>

static struct {
    uint64_t get, set, clear, hash, publish, read;
    uint64_t calls[258];
    unsigned count;
} p;

static uint64_t nanos(void) {
    struct timespec t;
    assert(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

extern __typeof__(llama_process) __real_llama_process;
int32_t __wrap_llama_process(struct llama_context *ctx, enum llama_process_type type,
                             struct llama_batch_ext *batch) {
    uint64_t start = nanos();
    int32_t result = __real_llama_process(ctx, type, batch);
    assert(p.count < sizeof(p.calls) / sizeof(*p.calls));
    p.calls[p.count++] = nanos() - start;
    return result;
}

extern __typeof__(llama_memory_clear) __real_llama_memory_clear;
void __wrap_llama_memory_clear(llama_memory_t memory, bool data) {
    uint64_t start = nanos();
    __real_llama_memory_clear(memory, data);
    p.clear += nanos() - start;
}

extern __typeof__(llama_state_seq_get_size) __real_llama_state_seq_get_size;
size_t __wrap_llama_state_seq_get_size(struct llama_context *ctx, llama_seq_id id) {
    uint64_t start = nanos();
    size_t result = __real_llama_state_seq_get_size(ctx, id);
    p.get += nanos() - start;
    return result;
}

extern __typeof__(llama_state_seq_get_data) __real_llama_state_seq_get_data;
size_t __wrap_llama_state_seq_get_data(struct llama_context *ctx, uint8_t *data, size_t n,
                                      llama_seq_id id) {
    uint64_t start = nanos();
    size_t result = __real_llama_state_seq_get_data(ctx, data, n, id);
    p.get += nanos() - start;
    return result;
}

extern __typeof__(llama_state_seq_set_data) __real_llama_state_seq_set_data;
size_t __wrap_llama_state_seq_set_data(struct llama_context *ctx, const uint8_t *data, size_t n,
                                      llama_seq_id id) {
    uint64_t start = nanos();
    size_t result = __real_llama_state_seq_set_data(ctx, data, n, id);
    p.set += nanos() - start;
    return result;
}

extern __typeof__(pc_commit) __real_pc_commit;
int __wrap_pc_commit(Store *s, Entry **entries, Entry *e) {
    uint64_t start = nanos();
    int result = __real_pc_commit(s, entries, e);
    p.publish += nanos() - start;
    return result;
}

extern __typeof__(pc_hash) __real_pc_hash;
uint64_t __wrap_pc_hash(const void *data, size_t length) {
    uint64_t start = nanos();
    uint64_t result = __real_pc_hash(data, length);
    p.hash += nanos() - start;
    return result;
}

extern __typeof__(pc_read_page) __real_pc_read_page;
int __wrap_pc_read_page(Store *s, Page *page, void *output) {
    uint64_t hash = p.hash;
    uint64_t start = nanos();
    int result = __real_pc_read_page(s, page, output);
    p.read += nanos() - start - (p.hash - hash);
    return result;
}

extern __typeof__(cc_metrics_read) __real_cc_metrics_read;
int64_t __wrap_cc_metrics_read(cc_cache *cache, cc_metrics *metrics) {
    int64_t rc = __real_cc_metrics_read(cache, metrics);
    fprintf(stderr, "ctx-probe {\"serialize_ns\":%" PRIu64 ",\"restore_ns\":%" PRIu64
            ",\"clear_ns\":%" PRIu64 ",\"hash_ns\":%" PRIu64 ",\"publish_ns\":%" PRIu64
            ",\"read_ns\":%" PRIu64 ",\"process_ns\":[",
            p.get, p.set, p.clear, p.hash, p.publish, p.read);
    for (unsigned i = 0; i < p.count; ++i)
        fprintf(stderr, "%s%" PRIu64, i ? "," : "", p.calls[i]);
    fputs("]}\n", stderr);
    p = (__typeof__(p)){0};
    return rc;
}
