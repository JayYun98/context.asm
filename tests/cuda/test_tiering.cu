#include "paged/cuda.h"
#include <cuda_runtime.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x); \
                                  return 1; } } while (0)

constexpr uint64_t P = 1 << 18;
constexpr uint64_t N = 2 * P + 37;

static int exercise(cc_cache *c, cc_async_device *api) {
    const uint32_t id = 17;
    cc_span key{&id, 1};
    std::vector<unsigned char> in(N), out(N);
    for (uint64_t i = 0; i < N; ++i) in[i] = (i * 13 + i / P) & 255;
    CHECK(cc_put(c, &id, 1, in.data(), N) && !cc_status(c));
    cc_ticket tickets[3];
    for (int i = 0; i < 3; ++i)
        CHECK(!cc_transfer_submit(c, key, i, CC_UPLOAD, &tickets[i]));
    CHECK(cc_tier_limits(c, 0, P, UINT64_MAX) == -EBUSY);
    CHECK(cc_cuda_fit(c, api, P, 3 * P, 3, 2, UINT64_MAX) == -EBUSY);
    for (int i = 2; i >= 0; --i) {
        int64_t result = cc_transfer_complete(c, tickets[i], 0, nullptr, 0);
        if (result == -EAGAIN) result = cc_transfer_complete(c, tickets[i], 1, nullptr, 0);
        CHECK(result == (i == 2 ? 37 : (int64_t)P));
    }
    for (int i = 0; i < 3; ++i)
        CHECK(!cc_transfer_submit(c, key, i, CC_DOWNLOAD, &tickets[i]));
    for (int i = 0; i < 3; ++i)
        CHECK(cc_transfer_complete(c, tickets[i], 1, out.data() + i * P, N - i * P) ==
              (i == 2 ? 37 : (int64_t)P));
    CHECK(in == out);
    cc_metrics metrics{};
    CHECK(!cc_metrics_read(c, &metrics));
    CHECK(metrics.uploads == 3 && metrics.downloads == 3 && !metrics.ram_bytes);
    CHECK(metrics.uploaded_bytes == N && metrics.downloaded_bytes == N);
    const void *payload;
    CHECK(cc_borrow_exact(c, &id, 1, &payload).bytes == N);
    CHECK(cc_tier(c) == CC_DEVICE && !std::memcmp(payload, in.data(), N));
    cc_tier_costs costs{1, 3, 20, 10};
    CHECK(!cc_tier_set_costs(c, &costs));
    CHECK(!cc_tier_limits(c, P * 3, P * 3, UINT64_MAX));
    CHECK(cc_tier_prefetch(c, key) == CC_PREFETCH_DEVICE);
    CHECK(!cc_tier_progress(c, 1));
    uint64_t bytes;
    CHECK(cc_tier_borrow_exact(c, key, &payload, &bytes) == CC_RESTORE);
    CHECK(cc_tier(c) == CC_RAM && bytes == N && !std::memcmp(payload, in.data(), N));
    CHECK(!cc_tier_limits(c, 0, 0, UINT64_MAX));
    CHECK(cc_tier_borrow_exact(c, key, &payload, &bytes) == CC_RECOMPUTE);
    CHECK(cc_borrow_exact(c, &id, 1, &payload).bytes == N);
    CHECK(cc_tier(c) == CC_FILE && !std::memcmp(payload, in.data(), N));
    CHECK(!cc_metrics_read(c, &metrics));
    CHECK(!metrics.device_errors && !metrics.device_bytes && metrics.device_evictions == 3);
    CHECK(!cc_cuda_fit(c, api, P, 3 * P, 3, 2, UINT64_MAX));
    CHECK(!api->user);
    CHECK(!cc_cuda_fit(c, api, P, 3 * P, 3, 2, 0));
    CHECK(api->user && api->capacity == 3 * P);
    CHECK(cc_borrow_exact(c, &id, 1, &payload).bytes == N && !std::memcmp(payload, in.data(), N));
    std::puts("CUDA pressure: busy -> release -> reattach -> exact");
    std::printf("CUDA H2D=%llu D2H=%llu bytes, evictions=%llu\n",
                (unsigned long long)metrics.uploaded_bytes,
                (unsigned long long)metrics.downloaded_bytes,
                (unsigned long long)metrics.device_evictions);
    return 0;
}

int main() {
    int device;
    cudaDeviceProp props{};
    CHECK(cudaGetDevice(&device) == cudaSuccess);
    CHECK(cudaGetDeviceProperties(&props, device) == cudaSuccess);
    std::printf("CUDA device %d: %s\n", device, props.name);
    char path[] = "/tmp/ctx-cuda-XXXXXX";
    CHECK(mkdtemp(path));
    int fd = open(path, O_RDONLY | O_DIRECTORY);
    cc_options opts{2, 4 * P, P, 3 * P, 4 * P, CC_IO_AUTO};
    uint8_t domain[32]{};
    cc_cache *c = cc_create_paged(&opts, domain);
    cc_async_device api{};
    int result = 1;
    if (fd >= 0 && c && cc_bind(c, fd, opts.slots) &&
        !cc_cuda_create(&api, P, 3 * P, 3, 2) && !cc_set_async_device(c, &api) &&
        !cc_tier_limits(c, 0, UINT64_MAX, UINT64_MAX)) {
        result = exercise(c, &api);
    } else {
        std::fprintf(stderr, "CUDA or paged store setup failed\n");
    }
    if (c && cc_destroy(c)) result = 1;
    if (api.user && cc_cuda_destroy(&api)) result = 1;
    if (fd >= 0) {
        unlinkat(fd, "ctx.index", 0);
        unlinkat(fd, "ctx.pages", 0);
        close(fd);
    }
    if (rmdir(path)) result = 1;
    if (!result) std::puts("CUDA tiering OK");
    return result;
}
