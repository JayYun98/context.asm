#ifndef CONTEXT_ASM_H
#define CONTEXT_ASM_H

#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct cc_cache cc_cache;
typedef struct { uint64_t tokens, bytes; } cc_result;
typedef struct { const uint32_t *ids; uint64_t count; } cc_span;

/* Linux x86-64 SysV only. One owner. Buffers are borrowed for the call. */
cc_cache *cc_create(uint64_t slots, uint64_t record_limit, const uint8_t domain[32]);
int64_t cc_destroy(cc_cache *cache);
uint64_t cc_put(cc_cache *, const uint32_t *ids, uint64_t count,
                const void *payload, uint64_t bytes);
cc_result cc_match(cc_cache *, const uint32_t *ids, uint64_t count,
                   void *out, uint64_t capacity);
cc_result cc_export(cc_cache *, const uint32_t *ids, uint64_t count,
                    void *out, uint64_t capacity);
uint64_t cc_import(cc_cache *, const void *record, uint64_t bytes);
uint64_t cc_tier(cc_cache *);

/* Keep dirfd open until detach (files = 0) or destroy. */
uint64_t cc_bind(cc_cache *, uint64_t dirfd, uint64_t files);
int64_t cc_status(cc_cache *);
int64_t cc_flush(cc_cache *, const uint32_t *ids, uint64_t count);
uint64_t cc_prefetch(cc_cache *, const uint32_t *ids, uint64_t count);
uint64_t cc_schedule(cc_cache *, const cc_span *spans, uint64_t count, uint64_t budget);

/* One file read per cache. Caller leaves the forked worker to cc_complete.
   Submit snapshots ids and returns 1 if started, 0 if busy/unavailable.
   Complete returns promoted tokens, 0 on miss/idle/discard or -11 while
   pending (wait == 0). A new installation invalidates a pending read.
   Rebinding or destroying drains and discards any outstanding worker. */
uint64_t cc_submit(cc_cache *, const uint32_t *ids, uint64_t count);
int64_t cc_complete(cc_cache *, uint64_t wait);

/* One request per connected blocking socket. Caller sets timeouts and closes. */
int64_t cc_serve(cc_cache *, uint64_t fd);
int64_t cc_fetch(cc_cache *, uint64_t fd, const uint32_t *ids, uint64_t count);

#ifdef __cplusplus
}
#endif
#endif
