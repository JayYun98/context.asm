# What happens while the next prompt loads

A worker is answering a short question. You know the next request will return to a much longer prompt. If the worker waits for the first answer to finish before it reads the checkpoint, the second user pays for the entire read.

The [RTX 4090 overlap run](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/overlap.json) recorded three events relative to the prefetch call:

| Elapsed | Observation |
|---:|---|
| 24.35 ms | The engine acknowledged the prefetch request. |
| 616.49 ms | The short response finished generating 100 tokens. |
| 1,073.11 ms | A poll reported that the long checkpoint was ready in RAM. |

At the first token of the short response, the read was still pending. The test then removed the temporary source files and reused 15,872 positions from RAM. That establishes overlap. The last timestamp is when the caller observed readiness, so subtracting the rows would not give a reliable latency saving.

## A hint, a read and a completed read

`cc_prefetch` gives Linux a readahead hint. It may warm the filesystem cache. It does not promise that a checkpoint has been verified or installed.

For a confirmed read, the [whole-record implementation](../../src/async.inc) snapshots the IDs and starts a worker with `cc_submit`. The parent can keep decoding. It calls `cc_complete(cache, 0)` to poll or passes 1 to wait. A positive result gives the promoted token count. A newer installation can make the pending result stale. Completion then discards it.

There is one pending file read per cache. The [page store](../../paged/async.c) reads missing pages and can use [Linux io_uring](../../paged/io.c) or a local worker. Some containers block ring setup. Inspect `ring_error`, `ring_reads` and `worker_reads` to see which backend ran.

## When is a GPU buffer safe to reuse?

The [CUDA adapter](../../paged/cuda.cu) assigns each lane a pinned host page, a stream and an event. A ticket identifies a queued upload or download. The engine can poll several outstanding tickets in any order.

Canceling a ticket prevents the result from being published. The transfer can still be touching its buffers. The caller must complete the ticket once, even after canceling it. The [queue implementation](../../paged/tiering.c) keeps the reservation until the fence retires. This is why resizing the device pool can report that it is busy.

## Fetching a record versus moving a session

If both processes know the same payload format, the [socket protocol](../cache.md#peer-transfers) exchanges a prefix query for one complete record. The caller opens a trusted connection, handles authentication and sets timeouts. The core does not listen for connections.

If several workers serve the same domain, ask the [replicated prefix index](../distributed.md) for owners. A lease can outlive a page. The client checks the advertised key in a staging cache before importing into the live cache. The optional [RDMA adapter](../../rdma/README.md) uses the same record envelope over a connected rsocket.

A session move needs an additional guarantee: the destination must be able to reopen its copy before the source forgets its own. The [handoff implementation](../../bindings/python/context_asm/migration.py) pauses at a token boundary and sends a list of page hashes. The receiver requests each missing page once, using the specified base if available. It checks the reassembled record, publishes it and reads it back before acknowledging the name and digest.

With `--move`, the source waits for the acknowledgment and a successful receiver exit. A dropped connection can leave two copies. Retry before resuming either one. In the [local test](../../benchmarks/sessions/REPORT.md#interrupts-and-server-restart), repeating an identical transfer sent no page bodies. The [SSH option](../sessions.md#move-a-session) uses the same protocol; that test ran on one host.

---

[Previous: Paged storage](pages.md) · [All articles](../README.md#how-it-works) · [Next: Session management](sessions.md)
