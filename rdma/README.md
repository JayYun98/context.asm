# Transfer v1 checkpoints over RDMA

Use this optional C library between trusted Linux x86-64 peers on a protected
RDMA fabric. It uses [rdma-core rsockets](https://github.com/linux-rdma/rdma-core/blob/master/librdmacm/man/rsocket.7.in)
and the existing [peer messages](../docs/cache.md#peer-transfers).
Both ends need stream rsockets. There is no TCP fallback. The domain and
record digest do not authenticate the peer or encrypt tokens and state.

## Build and test

Run these commands from the repository root. The software test needs Make,
NASM, a C11 compiler and binutils.

```sh
make -C rdma test
```

The test links the real assembly cache and the same [protocol code](peer.c)
with a Unix socket pair in place of rsockets. It forces short reads and writes,
crosses chunk boundaries and checks both directions against the core peer API.
A one-slot cache checks that rejected replies leave its old entry intact.
This test needs no RDMA packages and cannot verify a device.

For the library and [hardware exercise](exercise.c), install the rdma-core
development headers and libraries, including `librdmacm-dev` and
`libibverbs-dev` on Ubuntu. Build on both hosts:

```sh
make -C rdma all
```

Use two hosts with working RDMA devices, providers, permission to access
the devices and enough locked memory for the provider. Choose the server's
RDMA IPv4 address. Replace the example address on both hosts.

```sh
# Server
build/rdma-work/rdma-peer serve 192.0.2.10 7471
# Client, after the server prints "waiting for one RDMA client"
build/rdma-work/rdma-peer fetch 192.0.2.10 7471
```

Each process handles one request and has a 60-second alarm. Require both
exit codes to be zero. The server should print `cc_rdma_serve = 1`. The
client requests three IDs, recovers a two-token prefix and must print
`verified 1048579 payload bytes in RAM`. A server send alone does not prove
delivery. Without an RDMA device, expect a nonzero exit.

## Connect an index client

Include [context_rdma.h](context_rdma.h) with `-Irdma -I.`. Link the client
objects before `build/rdma-work/libcontext-rdma.a`, your context.asm library
and `-lrdmacm`, in that order. The archive contains no cache implementation.

1. Look up the local domain and token IDs in the index. Select an allowed
   endpoint that advertises this transport. Check that the advertised token
   count is positive and fits the local prompt. Use the local IDs and domain.
2. Open a fresh `rsocket(AF_INET, SOCK_STREAM, 0)` and call `rconnect` with
   that endpoint. Apply your own connection deadline. On the server, use
   `rbind`, `rlisten`, and `raccept`, then call `cc_rdma_serve(&peer, accepted)`.
   See [the executable](exercise.c) for setup and cleanup.
3. Request the indexed prefix exactly. Here `rs` is the connected rsocket.
   `domain` and `record_limit` are the values used for `cc_create`.

```c
cc_rdma_peer peer = {cache, domain, record_limit, 5000};
cc_span prefix = {local_ids, indexed_tokens};
int64_t n = cc_rdma_fetch(&peer, rs, prefix, prefix.count);
rclose(rs);
```

Only a positive result admits a record to RAM. Use `cc_borrow_exact` for the
returned token count. For longest-prefix lookup, pass the full prompt and
`min_tokens = 1`. A reply below the minimum fails before admission. Serving
returns 1 for a sent hit. Both functions return 0 for a miss, including a
different query domain, or negative errno on failure. Discard the connection
after every call. A retry needs a new rsocket. The caller owns connection
setup, teardown and retry policy.

## Limits and validation

Use one owner per cache. Keep the 32-byte domain and IDs stable until the
call returns. Each stream carries one `CTXGET01` query and one v1 record
or eight zero bytes. Token counts range from 1 to `CC_MAX_TOKENS`. The
server allocates at most 4 MiB for IDs and one `record_limit` buffer.
Set a practical limit between 85 and `CC_MAX_RECORD_BYTES`, including
the header and IDs. The fetcher checks the header, lengths, domain and
requested token range before allocating one bounded record. It compares
all returned IDs against the local prefix before reading the payload.
[cc_import](../src/record.inc) checks the cache domain, capacity and
digest before installation. An import rejection returns `-EBADMSG`.

A positive `timeout_ms` sets one monotonic deadline for all message I/O,
including partial transfers. The code uses nonblocking operations in
chunks of up to 64 KiB. It returns `-ETIMEDOUT` on expiry. The deadline
cannot interrupt a local cache operation, connection setup or `rclose`.

## Python

Run `make -C rdma shared` in the repository root with the development
packages installed. Load it alongside the matching page library. With
the [directory example](../docs/distributed.md), replace the TCP fetch:

```python
from context_asm.rdma import Rdma

transport = Rdma("build/rdma-work/libcontext-rdma.so", open_stream)
hit = directory.fetch(dest, ids, transfer=transport.fetch)
```

Supply `open_stream(address, timeout)` as a context manager that connects
with a deadline, yields the integer rsocket and calls `rclose` on exit.
The responder calls `transport.serve(source, accepted_rs, timeout=2)`
and closes the accepted rsocket. Use RDMA endpoints in the peer map;
the index still uses TCP. A Python socket descriptor cannot substitute
for an rsocket in this library.

`make test-index` uses a separate test library with a software stream.
It checks the Python bridge, record framing and admission, without
measuring fabric performance or verifying a hardware transfer.
