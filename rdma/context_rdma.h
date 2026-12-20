#ifndef CONTEXT_RDMA_H
#define CONTEXT_RDMA_H

#include "context.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    cc_cache *cache;
    const uint8_t *domain;
    uint64_t record_limit;
    int timeout_ms;
} cc_rdma_peer;

/* One request on a caller-owned, connected SOCK_STREAM rsocket. Use the
   domain and record limit from cc_create. Close with rclose on every path.
   Fetch returns admitted tokens, serve returns 1. Both return 0 for a miss
   or a negative errno on failure. Set min_tokens = query.count for exact. */
int64_t cc_rdma_fetch(const cc_rdma_peer *peer, int rs, cc_span query, uint64_t min_tokens);
int64_t cc_rdma_serve(const cc_rdma_peer *peer, int rs);

#ifdef __cplusplus
}
#endif
#endif
