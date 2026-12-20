#ifndef CC_RDMA_STREAM_H
#define CC_RDMA_STREAM_H

#include <sys/socket.h>

struct stream_ops {
    int (*get_flags)(int fd);
    ssize_t (*send)(int fd, const void *buf, size_t size, int flags);
    ssize_t (*recv)(int fd, void *buf, size_t size, int flags);
};

extern const struct stream_ops cc_rdma_stream;

#endif
