#include "context_rdma.h"

#include <arpa/inet.h>
#include <rdma/rsocket.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const uint8_t domain[CC_DOMAIN_BYTES] = "context.asm RDMA test only";
static const uint32_t ids[] = {0, 0xabcdef01, 42};
static uint8_t payload[1024 * 1024 + 3];

static int exercise(int rs, int serve)
{
    for (size_t i = 0; i < sizeof payload; i++)
        payload[i] = (uint8_t)(i ^ (i >> 8) ^ (i >> 16));
    uint64_t limit = CC_HEADER_BYTES + 2 * sizeof *ids + sizeof payload;
    cc_rdma_peer peer = {cc_create(1, limit, domain), domain, limit, 10000};
    if (!peer.cache) {
        fputs("cc_create failed\n", stderr);
        return 1;
    }
    int ok = 0;
    if (serve) {
        if (cc_put(peer.cache, ids, 2, payload, sizeof payload)) {
            int64_t result = cc_rdma_serve(&peer, rs);
            printf("cc_rdma_serve = %lld\n", (long long)result);
            ok = result == 1;
        }
    } else {
        int64_t result = cc_rdma_fetch(&peer, rs, (cc_span){ids, 3}, 2);
        printf("cc_rdma_fetch = %lld\n", (long long)result);
        const void *out;
        cc_result r = cc_borrow_exact(peer.cache, ids, 2, &out);
        ok = result == 2 && r.tokens == 2 && r.bytes == sizeof payload &&
             !memcmp(out, payload, sizeof payload);
        if (ok)
            printf("verified %zu payload bytes in RAM\n", sizeof payload);
    }
    cc_destroy(peer.cache);
    if (!ok)
        fputs("RDMA exercise failed\n", stderr);
    return !ok;
}

int main(int argc, char **argv)
{
    struct sockaddr_in addr = {.sin_family = AF_INET};
    if (argc != 4 || (strcmp(argv[1], "serve") && strcmp(argv[1], "fetch")) ||
        inet_pton(AF_INET, argv[2], &addr.sin_addr) != 1 ||
        addr.sin_addr.s_addr == INADDR_ANY || !argv[3][0] ||
        strspn(argv[3], "0123456789") != strlen(argv[3])) {
        fprintf(stderr, "usage: %s serve|fetch SERVER_IPV4 PORT\n", argv[0]);
        return 2;
    }
    unsigned long port = strtoul(argv[3], NULL, 10);
    if (!port || port > 65535) {
        fputs("port must be 1..65535\n", stderr);
        return 2;
    }
    addr.sin_port = htons(port);
    int serve = !strcmp(argv[1], "serve");
    alarm(60);
    int rs = rsocket(AF_INET, SOCK_STREAM, 0);
    if (rs < 0) {
        perror("rsocket");
        return 1;
    }
    int status = 1;
    if (serve) {
        if (rbind(rs, (struct sockaddr *)&addr, sizeof addr) || rlisten(rs, 1)) {
            perror("rbind/rlisten");
        } else {
            puts("waiting for one RDMA client");
            fflush(stdout);
            int client = raccept(rs, NULL, NULL);
            if (client < 0) {
                perror("raccept");
            } else {
                status = exercise(client, 1);
                if (rclose(client))
                    status = 1;
            }
        }
    } else if (rconnect(rs, (struct sockaddr *)&addr, sizeof addr)) {
        perror("rconnect");
    } else {
        status = exercise(rs, 0);
    }
    if (rclose(rs))
        status = 1;
    return status;
}
