#include "context_rdma.h"
#include "stream.h"

#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static int flags(int fd)
{
    return fcntl(fd, F_GETFL);
}

static ssize_t short_send(int fd, const void *p, size_t n, int mode)
{
    return send(fd, p, n > 17 ? 17 : n, mode);
}

static ssize_t short_recv(int fd, void *p, size_t n, int mode)
{
    return recv(fd, p, n > 13 ? 13 : n, mode);
}

const struct stream_ops cc_rdma_stream = {flags, short_send, short_recv};

static const uint8_t domain[32] = {1, [31] = 2};
static const uint8_t other[32] = {1, [31] = 3};
static const uint32_t ids[] = {0, 0xabcdef01, 42};
static const uint32_t wrong[] = {0, 0xabcdef02};
static const uint32_t sentinel[] = {77};
static const cc_span query = {ids, 3};
static const uint8_t payload[] = {0, 42, 255, 7, 4};
static const uint8_t large[131075] = {1, [65535] = 2, [65536] = 3, [131074] = 4};
enum { LIMIT = 88 + sizeof large };

static cc_rdma_peer cache(const uint8_t *key)
{
    cc_cache *c = cc_create(1, LIMIT, key);
    assert(c);
    return (cc_rdma_peer){c, key, LIMIT, 2000};
}

static void check_payload(cc_cache *c, const uint32_t *key, uint64_t count)
{
    const void *p;
    cc_result r = cc_borrow_exact(c, key, count, &p);
    assert(r.tokens == count && r.bytes == sizeof payload);
    assert(memcmp(p, payload, sizeof payload) == 0);
}

enum mode { BOTH, CORE_CLIENT, CORE_SERVER };

static void exchange(enum mode mode, const uint8_t *key, int hit)
{
    int s[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        close(s[0]);
        cc_rdma_peer src = cache(domain);
        assert(cc_put(src.cache, ids, 2, large, sizeof large));
        int64_t served = mode == CORE_SERVER ? cc_serve(src.cache, s[1])
                                             : cc_rdma_serve(&src, s[1]);
        assert(served == hit);
        close(s[1]);
        cc_destroy(src.cache);
        _exit(0);
    }
    close(s[1]);
    cc_rdma_peer dst = cache(key);
    int64_t n = mode == CORE_CLIENT ? cc_fetch(dst.cache, s[0], ids, 3)
                                    : cc_rdma_fetch(&dst, s[0], query, 1);
    assert(n == 2 * hit);
    const void *p;
    if (hit) {
        cc_result r = cc_borrow_exact(dst.cache, ids, 2, &p);
        assert(r.tokens == 2 && r.bytes == sizeof large);
        assert(!memcmp(p, large, sizeof large));
    } else {
        assert(!cc_borrow(dst.cache, ids, 3, &p).tokens);
    }
    close(s[0]);
    cc_destroy(dst.cache);
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && !WEXITSTATUS(status));
}

static size_t export_record(uint8_t *buf, const uint8_t *key, const uint32_t *tokens)
{
    cc_rdma_peer src = cache(key);
    assert(cc_put(src.cache, tokens, 2, payload, sizeof payload));
    cc_result r = cc_export(src.cache, tokens, 2, buf, LIMIT);
    assert(r.tokens == 2 && r.bytes == 88 + sizeof payload);
    cc_destroy(src.cache);
    return r.bytes;
}

static int64_t reply(cc_rdma_peer *dst, uint64_t min, const void *buf, size_t n)
{
    int s[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    if (buf) {
        assert(write(s[1], buf, n) == (ssize_t)n);
        assert(shutdown(s[1], SHUT_WR) == 0);
    }
    int64_t result = cc_rdma_fetch(dst, s[0], query, min);
    close(s[0]);
    close(s[1]);
    if (result <= 0)
        check_payload(dst->cache, sentinel, 1);
    return result;
}

static void responses(void)
{
    uint8_t buf[LIMIT];
    cc_rdma_peer dst = cache(domain);
    assert(cc_put(dst.cache, sentinel, 1, payload, sizeof payload));

    size_t n = export_record(buf, domain, wrong);
    assert(reply(&dst, 1, buf, n) == -EBADMSG);
    n = export_record(buf, other, ids);
    assert(reply(&dst, 1, buf, n) == -EBADMSG);
    dst.domain = other;
    assert(reply(&dst, 1, buf, n) == -EBADMSG);

    n = export_record(buf, domain, ids);
    assert(reply(&dst, 1, buf, n) == -EBADMSG);
    dst.domain = domain;
    assert(reply(&dst, 3, buf, n) == -EBADMSG);
    assert(reply(&dst, 1, buf, 7) == -ECONNRESET);
    assert(reply(&dst, 1, buf, n - 1) == -ECONNRESET);
    dst.record_limit = n - 1;
    assert(reply(&dst, 1, buf, 80) == -EMSGSIZE);
    dst.record_limit = n;
    const int corrupt[] = {0, 16, 24, 64, 72, 88};
    for (size_t i = 0; i < sizeof corrupt / sizeof *corrupt; i++) {
        buf[corrupt[i]] ^= 0x80;
        assert(reply(&dst, 1, buf, n) == -EBADMSG);
        buf[corrupt[i]] ^= 0x80;
    }
    dst.timeout_ms = 10;
    assert(reply(&dst, 1, NULL, 0) == -ETIMEDOUT);
    dst.timeout_ms = 2000;
    assert(reply(&dst, 2, buf, n) == 2);
    check_payload(dst.cache, ids, 2);
    cc_destroy(dst.cache);
}

static void requests(void)
{
    cc_rdma_peer src = cache(domain);
    int s[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    assert(cc_rdma_fetch(&src, s[0], query, 0) == -EINVAL);
    assert(cc_rdma_fetch(&src, s[0], (cc_span){ids, UINT64_MAX}, 1) == -EINVAL);
    uint8_t malformed[48] = "CTXGET01";
    memset(malformed + 8, 255, 8);
    assert(write(s[1], malformed, 48) == 48);
    assert(cc_rdma_serve(&src, s[0]) == -EBADMSG);
    close(s[0]);
    close(s[1]);
    cc_destroy(src.cache);
}

int main(void)
{
    alarm(15);
    exchange(BOTH, domain, 1);
    exchange(BOTH, other, 0);
    exchange(CORE_CLIENT, domain, 1);
    exchange(CORE_SERVER, domain, 1);
    requests();
    responses();
    puts("PASS: Unix stream, core interoperability, validation, timeout, RAM preservation and retry");
    return 0;
}
