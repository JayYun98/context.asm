#define _POSIX_C_SOURCE 200809L
#include "context_rdma.h"
#include "stream.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

_Static_assert(CC_RECORD_VERSION == 1 && CC_HEADER_BYTES == 80 && CC_DOMAIN_BYTES == 32,
               "requires context.asm record v1");

enum { QUERY_SIZE = 48, MIN_RECORD = CC_HEADER_BYTES + 4 + 1 };

struct transfer {
    int rs;
    int64_t deadline;
};

static int64_t now_ns(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts))
        return -1;
    return ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int begin(struct transfer *t, const cc_rdma_peer *peer, int rs)
{
    if (!peer || !peer->cache || !peer->domain || rs < 0 || peer->timeout_ms <= 0 ||
        peer->record_limit < MIN_RECORD || peer->record_limit > CC_MAX_RECORD_BYTES)
        return -EINVAL;
    if (cc_rdma_stream.get_flags(rs) < 0)
        return -EBADF;
    int64_t now = now_ns();
    if (now < 0)
        return -EIO;
    *t = (struct transfer){rs, now + peer->timeout_ms * 1000000LL};
    return 0;
}

static int transfer(struct transfer *t, const void *src, void *dst, size_t size)
{
    size_t offset = 0;
    for (;;) {
        int64_t now = now_ns();
        if (now < 0)
            return -EIO;
        if (now >= t->deadline)
            return -ETIMEDOUT;
        if (offset == size)
            return 0;
        size_t n = size - offset;
        if (n > 65536)
            n = 65536;
        ssize_t done = src
            ? cc_rdma_stream.send(t->rs, (const uint8_t *)src + offset, n,
                                  MSG_DONTWAIT | MSG_NOSIGNAL)
            : cc_rdma_stream.recv(t->rs, (uint8_t *)dst + offset, n, MSG_DONTWAIT);
        if (done > 0) {
            offset += done;
        } else if (done == 0) {
            return -ECONNRESET;
        } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
            struct timespec pause = {0, 50000};
            if (nanosleep(&pause, NULL) && errno != EINTR)
                return -EIO;
        } else if (errno != EINTR) {
            return errno ? -errno : -EIO;
        }
    }
}

static uint64_t load64(const uint8_t *p)
{
    uint64_t value;
    memcpy(&value, p, sizeof value);
    return value;
}

static int64_t receive_record(struct transfer *t, const cc_rdma_peer *peer,
                              cc_span query, uint64_t min_tokens)
{
    uint8_t header[CC_HEADER_BYTES];
    int rc = transfer(t, NULL, header, 8);
    if (rc || !load64(header))
        return rc;
    if (memcmp(header, "CTXASM01", 8))
        return -EBADMSG;
    rc = transfer(t, NULL, header + 8, sizeof header - 8);
    if (rc)
        return rc;

    uint64_t size = load64(header + 8);
    uint64_t count = load64(header + 16);
    if (size > peer->record_limit)
        return -EMSGSIZE;
    if (count < min_tokens || count > query.count || load64(header + 72) ||
        memcmp(header + 32, peer->domain, CC_DOMAIN_BYTES))
        return -EBADMSG;
    size_t ids_size = count * sizeof *query.ids;
    size_t start = sizeof header + ids_size;
    if (size <= start || load64(header + 24) != size - start)
        return -EBADMSG;

    uint8_t *record = malloc(size);
    if (!record)
        return -ENOMEM;
    memcpy(record, header, sizeof header);
    rc = transfer(t, NULL, record + sizeof header, ids_size);
    if (!rc && memcmp(record + sizeof header, query.ids, ids_size))
        rc = -EBADMSG;
    if (!rc)
        rc = transfer(t, NULL, record + start, size - start);
    if (!rc && !cc_import(peer->cache, record, size))
        rc = -EBADMSG;
    free(record);
    return rc ? rc : (int64_t)count;
}

int64_t cc_rdma_fetch(const cc_rdma_peer *peer, int rs, cc_span query, uint64_t min_tokens)
{
    if (!query.ids || !min_tokens || min_tokens > query.count || query.count > CC_MAX_TOKENS)
        return -EINVAL;
    struct transfer t;
    int rc = begin(&t, peer, rs);
    if (rc)
        return rc;
    uint8_t header[QUERY_SIZE] = "CTXGET01";
    memcpy(header + 8, &query.count, 8);
    memcpy(header + 16, peer->domain, CC_DOMAIN_BYTES);
    rc = transfer(&t, header, NULL, sizeof header);
    if (!rc)
        rc = transfer(&t, query.ids, NULL, query.count * sizeof *query.ids);
    if (rc)
        return rc;
    return receive_record(&t, peer, query, min_tokens);
}

int64_t cc_rdma_serve(const cc_rdma_peer *peer, int rs)
{
    struct transfer t;
    int rc = begin(&t, peer, rs);
    if (rc)
        return rc;
    uint8_t header[QUERY_SIZE];
    rc = transfer(&t, NULL, header, sizeof header);
    if (rc)
        return rc;
    uint64_t count = load64(header + 8);
    if (memcmp(header, "CTXGET01", 8) || !count || count > CC_MAX_TOKENS)
        return -EBADMSG;

    size_t ids_size = count * sizeof(uint32_t);
    uint32_t *ids = malloc(ids_size);
    if (!ids)
        return -ENOMEM;
    rc = transfer(&t, NULL, ids, ids_size);
    uint8_t *record = NULL;
    cc_result result = {0};
    if (!rc && !memcmp(header + 16, peer->domain, CC_DOMAIN_BYTES)) {
        record = malloc(peer->record_limit);
        if (!record)
            rc = -ENOMEM;
        else
            result = cc_export(peer->cache, ids, count, record, peer->record_limit);
    }
    free(ids);
    if (!rc && result.bytes && memcmp(record + 32, peer->domain, CC_DOMAIN_BYTES))
        rc = -EBADMSG;
    if (!rc) {
        uint64_t miss = 0;
        rc = result.bytes ? transfer(&t, record, NULL, result.bytes)
                          : transfer(&t, &miss, NULL, sizeof miss);
    }
    free(record);
    return rc ? rc : !!result.bytes;
}
