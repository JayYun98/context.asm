#include "pager.hpp"
#ifndef CTX_DS41_NO_URING
#include <liburing.h>
#endif
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>

namespace ctx {
namespace {
std::atomic<int64_t> submitted{}, retried{}, payload{}, predicted{};
std::atomic<int64_t> native_reads{}, rows{};
std::atomic<int> unavailable{};

#ifndef CTX_DS41_NO_URING
struct Ring {
    io_uring queue{};
    bool ready = false;
    Ring() {
        if (unavailable.load()) return;
        const int err = io_uring_queue_init(depth, &queue, 0);
        if (err < 0) unavailable.store(-err);
        else ready = true;
    }
    ~Ring() { if (ready) io_uring_queue_exit(&queue); }
};

#endif
[[noreturn]] void fatal(int err) {
    // Returning a slot while the kernel might still write to it corrupts the next expert.
    std::fprintf(stderr, "context-ds41: unresolved ring completions (%d)\n", err);
    std::abort();
}
}

void read_batch(const Read *reads, int n, bool *ok) {
    if (n < 1 || n > depth) fatal(-EINVAL);
#ifdef CTX_DS41_NO_URING
    (void) reads;
    unavailable.store(ENOSYS);
    for (int i = 0; i < n; ++i) ok[i] = false;
#else
    thread_local Ring ring;
    int pending = 0;
    for (int i = 0; i < n; ++i) {
        ok[i] = false;
        const auto &r = reads[i];
        if (!ring.ready || r.fd < 0 || r.length > INT_MAX || r.minimum > r.length || !r.minimum) continue;
        auto *sqe = io_uring_get_sqe(&ring.queue);
        if (!sqe) fatal(-ENOSPC);
        io_uring_prep_read(sqe, r.fd, r.dst, r.length, r.start);
        io_uring_sqe_set_data64(sqe, i);
        ++pending;
    }
    for (int sent = 0; sent < pending;) {
        int ret = io_uring_submit(&ring.queue);
        if (ret == -EINTR) continue;
        if (ret <= 0) fatal(ret);
        sent += ret;
    }
    while (pending-- > 0) {
        io_uring_cqe *cqe;
        int ret;
        do { ret = io_uring_wait_cqe(&ring.queue, &cqe); } while (ret == -EINTR);
        if (ret < 0) fatal(ret);
        const auto i = io_uring_cqe_get_data64(cqe);
        if (i >= static_cast<unsigned>(n)) fatal(-EIO);
        ok[i] = cqe->res >= 0 && static_cast<size_t>(cqe->res) >= reads[i].minimum;
        io_uring_cqe_seen(&ring.queue, cqe);
    }
#endif
}

bool row(int fd, void *dst, size_t length, uint64_t offset) {
    if (!cc_ds41_read(fd, dst, length, offset, length)) return false;
    ++rows;
    return true;
}
void account(bool via_ring, bool via_native, bool ahead, size_t bytes) {
    (via_ring ? submitted : (via_native ? native_reads : retried))++;
    payload += bytes;
    if (ahead) predicted++;
}
Totals totals() {
    return {submitted.load(), native_reads.load(), retried.load(), payload.load(), predicted.load(),
            rows.load(), unavailable.load()};
}
}
