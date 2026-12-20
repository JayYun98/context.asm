#include "paged/cuda.h"
#include <cuda_runtime.h>
#include <cerrno>
#include <new>

namespace {
struct Lane {
    cudaStream_t stream;
    cudaEvent_t done;
};

struct Adapter {
    unsigned char *device, *host;
    uint64_t page, depth;
    Lane *lanes;
};

int64_t start(void *user, uint64_t i, uint64_t op, uint64_t offset, uint64_t n) {
    Adapter *a = static_cast<Adapter *>(user);
    Lane &lane = a->lanes[i];
    auto *host = a->host + i * a->page;
    auto *device = a->device + offset;
    cudaError_t rc = op == CC_UPLOAD
        ? cudaMemcpyAsync(device, host, n, cudaMemcpyHostToDevice, lane.stream)
        : cudaMemcpyAsync(host, device, n, cudaMemcpyDeviceToHost, lane.stream);
    if (rc == cudaSuccess) rc = cudaEventRecord(lane.done, lane.stream);
    if (rc == cudaSuccess) return 0;
    cudaStreamSynchronize(lane.stream);
    return -EIO;
}

int64_t fence(void *user, uint64_t i, uint64_t wait) {
    Lane &lane = static_cast<Adapter *>(user)->lanes[i];
    cudaError_t rc = wait ? cudaEventSynchronize(lane.done) : cudaEventQuery(lane.done);
    if (!wait && rc == cudaErrorNotReady) return -EAGAIN;
    if (rc == cudaSuccess) return 0;
    cudaStreamSynchronize(lane.stream);
    return -EIO;
}

int dispose(Adapter *a) {
    int rc = 0;
    for (uint64_t i = 0; i < a->depth; ++i) {
        Lane &l = a->lanes[i];
        if (l.done && cudaEventDestroy(l.done) != cudaSuccess) rc = -EIO;
        if (l.stream && cudaStreamDestroy(l.stream) != cudaSuccess) rc = -EIO;
    }
    if (a->device && cudaFree(a->device) != cudaSuccess) rc = -EIO;
    if (a->host && cudaFreeHost(a->host) != cudaSuccess) rc = -EIO;
    delete[] a->lanes;
    delete a;
    return rc;
}
}

extern "C" int64_t cc_cuda_destroy(cc_async_device *api) {
    if (!api || !api->user || api->start != start || api->fence != fence) return -EINVAL;
    int rc = dispose(static_cast<Adapter *>(api->user));
    *api = {};
    return rc;
}

extern "C" int64_t cc_cuda_create(cc_async_device *out, uint64_t page, uint64_t capacity,
                                   uint64_t depth, uint64_t threshold) {
    if (!out || page < 4096 || page > (1u << 20) || (page & (page - 1)) ||
        !capacity || capacity % page || capacity / page > UINT32_MAX ||
        !depth || depth > 1024 || !threshold || threshold > UINT32_MAX) return -EINVAL;
    auto *a = new (std::nothrow) Adapter{};
    if (!a) return -ENOMEM;
    a->page = page;
    a->lanes = new (std::nothrow) Lane[depth]{};
    if (!a->lanes) {
        delete a;
        return -ENOMEM;
    }
    a->depth = depth;
    cudaError_t rc = cudaMalloc(reinterpret_cast<void **>(&a->device), capacity);
    if (rc == cudaSuccess)
        rc = cudaMallocHost(reinterpret_cast<void **>(&a->host), page * depth);
    for (uint64_t i = 0; i < depth && rc == cudaSuccess; ++i) {
        Lane &l = a->lanes[i];
        rc = cudaStreamCreateWithFlags(&l.stream, cudaStreamNonBlocking);
        if (rc == cudaSuccess) rc = cudaEventCreateWithFlags(&l.done, cudaEventDisableTiming);
    }
    if (rc != cudaSuccess) {
        dispose(a);
        return rc == cudaErrorMemoryAllocation ? -ENOMEM : -EIO;
    }
    *out = {a, a->host, page, capacity, depth, threshold, start, fence};
    return 0;
}

extern "C" int64_t cc_cuda_fit(cc_cache *cache, cc_async_device *api, uint64_t page,
                                uint64_t ceiling, uint64_t depth, uint64_t threshold,
                                uint64_t reserve) {
    if (!cache || !api || page < 4096 || page > (1u << 20) || (page & (page - 1)) ||
        ceiling % page || ceiling / page > UINT32_MAX || !depth || depth > 1024 ||
        !threshold || threshold > UINT32_MAX ||
        (api->user && (api->start != start || api->fence != fence ||
                       api->page_bytes != page))) return -EINVAL;
    size_t available, total;
    if (cudaMemGetInfo(&available, &total) != cudaSuccess) return -EIO;
    const uint64_t usable = available + (api->user ? api->capacity : 0);
    const uint64_t room = usable > reserve ? (usable - reserve) / page * page : 0;
    const uint64_t target = room < ceiling ? room : ceiling;
    if (api->user) {
        if (target == api->capacity && api->depth == depth && api->promote_after == threshold)
            return 0;
        cc_metrics m{};
        int64_t rc = cc_metrics_read(cache, &m);
        if (rc) return rc;
        rc = cc_tier_limits(cache, m.ram_limit, 0, m.storage_limit);
        if (rc) return rc;
        rc = cc_set_async_device(cache, nullptr);
        if (rc) return rc;
        rc = cc_cuda_destroy(api);
        if (rc) return rc;
    }
    if (!target) return 0;
    int64_t rc = cc_cuda_create(api, page, target, depth, threshold);
    if (rc) return rc;
    rc = cc_set_async_device(cache, api);
    if (rc) cc_cuda_destroy(api);
    return rc;
}
