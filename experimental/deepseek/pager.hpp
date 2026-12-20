#pragma once
#include <cstddef>
#include <cstdint>

namespace ctx {
extern "C" int cc_ds41_read(int, void *, size_t, uint64_t, size_t);
constexpr int depth = 3;  // one routed expert: gate, up, down
struct Read {
    int fd;
    void *dst;
    uint64_t start;
    size_t length, minimum;
};
struct Totals {
    int64_t ring, native, fallback, bytes, ahead, engram;
    int setup_error;
};

// The caller owns the slots until all completions have been consumed.
// A false result for one read requests a retry via the backend's buffered path.
void read_batch(const Read *reads, int n, bool *ok);
void account(bool via_ring, bool via_native, bool ahead, size_t bytes);
bool row(int fd, void *dst, size_t length, uint64_t offset);
Totals totals();
}
