#ifndef CONTEXT_ASM_H
#define CONTEXT_ASM_H

#include <stdint.h>
#define CC_ABI_VERSION 1u
#define CC_RECORD_VERSION 1u
#define CC_HEADER_BYTES 80u
#define CC_DOMAIN_BYTES 32u
#define CC_MAX_SLOTS 1024u
#define CC_MAX_TOKENS 1048576u
#define CC_MAX_RECORD_BYTES 0x7ffff000u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cc_cache cc_cache;
typedef struct { uint64_t tokens, bytes; } cc_result;
typedef struct { const uint32_t *ids; uint64_t count; } cc_span;

/* Linux x86-64 SysV (LP64). One owner per cache; no concurrent calls.
   Version numbers identify independent binary and on-disk contracts. */
uint32_t cc_abi_version(void);
uint32_t cc_record_version(void);
enum { CC_MISS = 0, CC_RAM = 1, CC_FILE = 2 };

/* Caller buffers must be valid for the call. The domain is copied.
   record_limit includes CC_HEADER_BYTES + 4 * count + payload bytes.
   Create returns NULL on error; other calls require a live cache. */
cc_cache *cc_create(uint64_t slots, uint64_t record_limit, const uint8_t domain[32]);
int64_t cc_destroy(cc_cache *cache);

/* Both writes return 1 on RAM admission. Check cc_status for durability.
   A writer fills exactly bytes in cache scratch and returns the written size.
   Do not retain dst, reenter this cache, or unwind through the callback.
   A short/failed write publishes nothing. */
typedef uint64_t (*cc_writer)(void *user, void *dst, uint64_t bytes);
uint64_t cc_capture(cc_cache *, const uint32_t *ids, uint64_t count,
                    void *user, uint64_t bytes, cc_writer writer);
uint64_t cc_put(cc_cache *, const uint32_t *ids, uint64_t count,
                const void *payload, uint64_t bytes);

/* Longest complete prefix; {0,0} on miss or short destination. Borrow sets
   *payload to NULL on miss, otherwise to read-only bytes valid until the
   next call on this cache (except cc_tier and cc_status). */
cc_result cc_borrow(cc_cache *, const uint32_t *ids, uint64_t count,
                    const void **payload);
/* As above, but refuse a shorter prefix. For engines that must keep
   the original full prefill shape to reproduce generated tokens. */
cc_result cc_borrow_exact(cc_cache *, const uint32_t *ids, uint64_t count,
                          const void **payload);
cc_result cc_match(cc_cache *, const uint32_t *ids, uint64_t count,
                   void *out, uint64_t capacity);
/* Export copies a whole record (result.bytes includes header and IDs).
   Import validates a whole record and admits it to RAM only. */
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
