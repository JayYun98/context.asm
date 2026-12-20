# Finding the worker that still has a prefix

Suppose a client needs IDs `[7, 9, 2]`. A advertises two positions and B advertises one. The client tries A first. If A has already evicted that record, the client can still fetch B's one-position record. No directory entry is proof that bytes are available.

The [optional directory](../bindings/python/context_asm/index.py) stores lengths, SHA-256 digests of the domain and little-endian token IDs, and owner names. Only the selected data peer sees the IDs in a request. Digests can reveal repeated prompts and allow guessing. Restrict both ports to trusted participants: these protocols have no authentication or encryption. Use a different 32-byte domain per tenant, model, adapter format and execution profile.

## Start two replicas

On Linux x86-64 run `make paged` in the checkout. Use the same environment for each process. Run each command in a separate terminal. Use your cache's domain in place of the example.

```sh
export PYTHONPATH="$PWD/bindings/python"
export DOMAIN=000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f
python3 -m context_asm.index --port 7410 --domain "$DOMAIN" --owner a --owner b
python3 -m context_asm.index --port 7411 --domain "$DOMAIN" --owner a --owner b
```

Run replicas on separate hosts for failure isolation. Use `--bind` to change the default loopback address. A process can instead run `Replica(address, domain, owners).serve_forever()` on its own thread. Replicas keep metadata in memory. Publishers refresh every replica independently. They need no quorum; during a partition readers can see a stale or incomplete union.

## Publish and read

Use this setup in both Python processes. Set peer endpoints locally so a directory response cannot supply an arbitrary destination.

```python
from context_asm import Cache
from context_asm.index import Directory

domain = bytes(range(32))
host = "127.0.0.1"
peers = {"a": (host, 7420), "b": (host, 7421)}
directory = Directory(domain, [(host, 7410), (host, 7411)], peers)
```

Run this one-request owner first:

```python
import socket

with Cache(domain) as source, socket.create_server(peers["a"]) as listener:
    source.put([7, 9], b"opaque state")
    print("replica acknowledgments:", directory.publish("a", source, ttl=60))
    with listener.accept()[0] as conn:
        source.serve(conn)
    directory.publish("a", None)
```

Run the reader within 60 seconds:

```python
with Cache(domain) as dest:
    ids = [7, 9, 2]
    hit = directory.fetch(dest, ids)
    if hit:
        print(hit.owner, hit.tokens, dest.match(ids[:hit.tokens], exact=True).payload)
    else:
        print("run cold")
```

Expected: `a 2 b'opaque state'`. Use `exact=True` on `fetch` when shorter records cannot satisfy the request. For a persistent destination, call `dest.flush(ids[:hit.tokens])` after accepting the import. A transfer uses a temporary RAM cache sized for one maximum record plus serialization buffers. Only an exact match for the advertised prefix enters the live cache. The adapter must still validate its own payload.

## Operating limits

- Use one publisher per owner. Publish again after changes and before the lease expires (1–300 seconds). Each publication replaces that owner's committed keys. Passing `None` withdraws them. After a restart, a replica learns keys on the next refresh.
- Each replica handles one exchange at a time, up to 32 owners and 1,024 keys each. Clients query up to eight replicas concurrently. A lookup first asks for candidate lengths, then hashes only those prefixes in one pass. `locate` returns longest first with ties sorted by owner. No response counts as a miss. A publish result of zero means no acknowledgment.
- Run cache operations on the owning thread. The directory timeout applies to each metadata frame. TCP data sockets use per-operation timeouts. Bound connection handling and total retries in your application. To substitute rsockets see [RDMA](../rdma/README.md#python).
- Run `make test-index` for replica loss, expiration, malformed publication, stale data, fallback, restart and the optional transport seam. These are loopback checks. They require no RDMA device.
