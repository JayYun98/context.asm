#ifndef CC_PAGED_CUDA_H
#define CC_PAGED_CUDA_H

#include "paged.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Keep the current CUDA device fixed. Detach or destroy the cache before
   releasing its adapter. Pass only a successful create result to destroy. */
int64_t cc_cuda_create(cc_async_device *out, uint64_t page_bytes, uint64_t capacity,
                       uint64_t depth, uint64_t promote_after);
int64_t cc_cuda_destroy(cc_async_device *);
/* Call at a request boundary with a zeroed api or this cache's attached
   CUDA adapter. Shrinks or regrows a disposable mirror, preserving headroom.
   Reap tickets first. On allocation failure a detached cache stays usable. */
int64_t cc_cuda_fit(cc_cache *, cc_async_device *, uint64_t page_bytes,
                    uint64_t ceiling, uint64_t depth, uint64_t promote_after,
                    uint64_t reserve_bytes);

#ifdef __cplusplus
}
#endif
#endif
