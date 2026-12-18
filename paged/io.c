#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE
#endif
#include "io.h"
#include "platform.h"

#include <linux/io_uring.h>

struct pc_ring {
    int fd;
    unsigned pending;
    int error;

    char *shared;
    size_t shared_size, sqes_size;
    struct io_uring_sqe *sqes;
    struct io_uring_cqe *cqes;
    unsigned *sq_tail, *indices, *cq_head, *cq_tail;
    unsigned sq_mask, cq_mask;
};

static long map(int fd, size_t size, long offset)
{
    return os(__NR_mmap, 0, size, PROT_READ | PROT_WRITE,
               fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED, fd, offset);
}

int pc_ring_open(pc_ring **out)
{
    if (!out)
        return -EINVAL;
    *out = NULL;
    struct io_uring_params p = {0};
    int fd = os(__NR_io_uring_setup, PC_IO_DEPTH, (long)&p, 0, 0, 0, 0);
    if (fd < 0)
        return fd;

    long addr = -EOPNOTSUPP;
    if (!(p.features & IORING_FEAT_SINGLE_MMAP))
        goto fail;
    addr = map(-1, sizeof(pc_ring), 0);
    if (addr < 0)
        goto fail;
    pc_ring *r = (pc_ring *)addr;
    r->fd = fd;
    size_t sq = p.sq_off.array + p.sq_entries * sizeof(unsigned);
    size_t cq = p.cq_off.cqes + p.cq_entries * sizeof(struct io_uring_cqe);
    r->shared_size = sq > cq ? sq : cq;
    r->sqes_size = p.sq_entries * sizeof(struct io_uring_sqe);
    addr = map(fd, r->shared_size, IORING_OFF_SQ_RING);
    if (addr < 0)
        goto fail_maps;
    r->shared = (char *)addr;
    addr = map(fd, r->sqes_size, IORING_OFF_SQES);
    if (addr < 0)
        goto fail_maps;
    r->sqes = (void *)addr;
    r->sq_tail = (void *)(r->shared + p.sq_off.tail);
    r->indices = (void *)(r->shared + p.sq_off.array);
    r->sq_mask = p.sq_entries - 1;
    r->cqes = (void *)(r->shared + p.cq_off.cqes);
    r->cq_head = (void *)(r->shared + p.cq_off.head);
    r->cq_tail = (void *)(r->shared + p.cq_off.tail);
    r->cq_mask = p.cq_entries - 1;
    *out = r;
    return 0;

fail_maps:
    release(r->shared, r->shared_size);
    release(r, sizeof(*r));
fail:
    os(__NR_close, fd, 0, 0, 0, 0, 0);
    return (int)addr;
}

int pc_ring_post(pc_ring *r, int fd, const pc_read *items, unsigned count)
{
    if (!r || !items || !count || count > PC_IO_DEPTH)
        return -EINVAL;
    if (r->pending)
        return -EBUSY;
    if (fd < 0)
        return -EBADF;

    unsigned tail = *r->sq_tail;
    for (unsigned i = 0; i < count; ++i) {
        const pc_read *in = items + i;
        if (!in->dst || !in->size || in->offset > INT64_MAX)
            return -EINVAL;
        unsigned slot = (tail + i) & r->sq_mask;
        r->indices[slot] = slot;
        r->sqes[slot] = (struct io_uring_sqe){
            .opcode = IORING_OP_READ,
            .flags = IOSQE_ASYNC,
            .fd = fd,
            .off = in->offset,
            .addr = (uintptr_t)in->dst,
            .len = in->size,
            .user_data = in->size,
        };
    }
    r->error = 0;
    __atomic_store_n(r->sq_tail, tail + count, __ATOMIC_RELEASE);
    while (r->pending < count) {
        int n = os(__NR_io_uring_enter, r->fd, count - r->pending, 0, 0, 0, 0);
        if (n == -EINTR)
            continue;
        if (n <= 0) {
            /* Without SQPOLL the kernel consumes SQEs only during submission. */
            __atomic_store_n(r->sq_tail, tail + r->pending, __ATOMIC_RELEASE);
            if (r->pending)
                pc_ring_reap(r, 1);
            return n ? n : -EIO;
        }
        r->pending += n;
    }
    return 0;
}

int pc_ring_reap(pc_ring *r, int wait)
{
    if (!r || !r->pending)
        return -EINVAL;

    do {
        int rc = os(__NR_io_uring_enter, r->fd, 0, wait != 0,
                    IORING_ENTER_GETEVENTS, 0, 0);
        if (rc < 0 && rc != -EINTR && !r->error)
            r->error = rc;
        unsigned head = *r->cq_head;
        unsigned tail = __atomic_load_n(r->cq_tail, __ATOMIC_ACQUIRE);
        while (head != tail) {
            const struct io_uring_cqe *cqe = &r->cqes[head++ & r->cq_mask];
            if (!r->error && (cqe->res < 0 || (unsigned)cqe->res != cqe->user_data))
                r->error = cqe->res < 0 ? cqe->res : -EIO;
            --r->pending;
        }
        __atomic_store_n(r->cq_head, head, __ATOMIC_RELEASE);
    } while (wait && r->pending);

    if (r->pending)
        return 0;
    return r->error ? r->error : 1;
}

void pc_ring_close(pc_ring *r)
{
    if (!r)
        return;
    if (r->pending)
        pc_ring_reap(r, 1);
    release(r->sqes, r->sqes_size);
    release(r->shared, r->shared_size);
    os(__NR_close, r->fd, 0, 0, 0, 0, 0);
    release(r, sizeof(*r));
}
