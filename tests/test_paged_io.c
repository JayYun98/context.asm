#define _POSIX_C_SOURCE 200809L
#include "paged/io.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static void pending_poll(pc_ring *ring)
{
    /* A pipe keeps the read pending until after the poll, even on a warm cache. */
    int fds[2];
    CHECK(pipe(fds) == 0);
    char dst = 0;
    pc_read read = { &dst, 0, 1 };
    CHECK(pc_ring_post(ring, fds[0], &read, 1) == 0);
    CHECK(pc_ring_reap(ring, 0) == 0);
    CHECK(pc_ring_post(ring, fds[0], &read, 1) == -EBUSY);
    CHECK(write(fds[1], "x", 1) == 1);
    int rc;
    do {
        rc = pc_ring_reap(ring, 0);
    } while (!rc);
    CHECK(rc == 1 && dst == 'x');
    char pair[2][2] = {{0}};
    pc_read batch[] = {{pair[0], 0, 2}, {pair[1], 0, 2}};
    CHECK(pc_ring_post(ring, fds[0], batch, 2) == 0);
    CHECK(write(fds[1], "a", 1) == 1);
    int unread;
    do {
        CHECK(pc_ring_reap(ring, 0) == 0);
        CHECK(ioctl(fds[0], FIONREAD, &unread) == 0);
    } while (unread);
    CHECK(pc_ring_reap(ring, 0) == 0);
    CHECK(write(fds[1], "bc", 2) == 2);
    CHECK(pc_ring_reap(ring, 1) == -EIO);
    int first = pair[0][0] == 'a' ? 0 : 1;
    CHECK(!memcmp(pair[first], "a", 2) && !memcmp(pair[1 - first], "bc", 2));
    close(fds[0]);
    close(fds[1]);
    puts("PASS pending poll, busy, poll completion, deferred short-read error");
}

int main(void)
{
    alarm(30);
    pc_ring_close(NULL);
    pc_ring *ring = (pc_ring *)1;
    int rc = pc_ring_open(&ring);
    if (rc < 0) {
        CHECK(ring == NULL);
        fprintf(stderr, "pc_ring_open: %d (%s)\n", rc, strerror(-rc));
        return 1;
    }
    CHECK(rc == 0 && ring);
    CHECK(pc_ring_reap(ring, 0) == -EINVAL);
    pending_poll(ring);

    char path[] = "/tmp/paged-io-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    int write_only = open(path, O_WRONLY);
    CHECK(write_only >= 0);
    CHECK(unlink(path) == 0);
    unsigned char src[8192], dst[PC_IO_DEPTH][128];
    for (unsigned i = 0; i < sizeof(src); ++i)
        src[i] = (i * 37 + i / 256) & 255;
    CHECK(write(fd, src, sizeof(src)) == sizeof(src));

    pc_read items[PC_IO_DEPTH];
    for (unsigned i = 0; i < PC_IO_DEPTH; ++i)
        items[i] = (pc_read){ dst[i], (i * 7 % PC_IO_DEPTH) * 499 + 3, 128 - i };

    CHECK(pc_ring_post(ring, fd, items, 0) == -EINVAL);
    CHECK(pc_ring_post(ring, fd, items, PC_IO_DEPTH + 1) == -EINVAL);
    CHECK(pc_ring_post(ring, -1, items, 1) == -EBADF);
    CHECK(pc_ring_post(ring, write_only, items, 1) == 0);
    CHECK(pc_ring_reap(ring, 1) == -EBADF);
    close(write_only);

    for (unsigned n = 1; n <= PC_IO_DEPTH; ++n) {
        memset(dst, 0, sizeof(dst));
        CHECK(pc_ring_post(ring, fd, items, n) == 0);
        CHECK(pc_ring_post(ring, fd, items, 1) == -EBUSY);
        CHECK(pc_ring_reap(ring, 1) == 1);
        CHECK(pc_ring_reap(ring, 0) == -EINVAL);
        for (unsigned i = 0; i < n; ++i)
            CHECK(!memcmp(dst[i], src + items[i].offset, items[i].size));
    }
    CHECK(lseek(fd, 0, SEEK_CUR) == sizeof(src));
    puts("PASS kernel error, reuse, 1..16 disjoint positioned reads, queue wrap");

    for (unsigned available = 0; available <= 1; ++available) {
        memset(dst, 0, sizeof(dst));
        items[0].offset = sizeof(src) - available;
        CHECK(pc_ring_post(ring, fd, items, PC_IO_DEPTH) == 0);
        rc = pc_ring_reap(ring, 0);
        if (!rc)
            rc = pc_ring_reap(ring, 1);
        CHECK(rc == -EIO);
        CHECK(dst[0][0] == (available ? src[sizeof(src) - 1] : 0));
        for (unsigned i = 1; i < PC_IO_DEPTH; ++i)
            CHECK(!memcmp(dst[i], src + items[i].offset, items[i].size));
    }
    puts("PASS EOF and short read drain the rest of the batch");

    items[0].offset = 3;
    memset(dst, 0, sizeof(dst));
    CHECK(pc_ring_post(ring, fd, items, PC_IO_DEPTH) == 0);
    pc_ring_close(ring);
    for (unsigned i = 0; i < PC_IO_DEPTH; ++i)
        CHECK(!memcmp(dst[i], src + items[i].offset, items[i].size));
    close(fd);
    puts("PASS reuse after error and close with outstanding reads");
    return 0;
}
