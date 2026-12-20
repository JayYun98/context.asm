#include "stream.h"

#include <fcntl.h>
#include <rdma/rsocket.h>

static int get_flags(int rs)
{
    return rfcntl(rs, F_GETFL);
}

const struct stream_ops cc_rdma_stream = {get_flags, rsend, rrecv};
