# Checkpoint cache reference

The [C API](../context.h) uses the Linux x86-64 System V ABI. Each cache has one owner. The caller supplies valid buffers for the duration of each call. The engine decides which bytes to save and validates the payload before resuming.

## Save and restore a prefix

Link your program with `build/context.o`. This example assumes the engine has already run the first `prefix_len` tokens and serialized its state. All lengths and capacities except token counts are in bytes.

```c
#include "context.h"

cc_cache *cache = cc_create(2, 128ULL << 20, domain);
if (cache) {
	/* Each record can occupy up to 128 MiB in this example. */
	if (cc_put(cache, ids, prefix_len, state, state_bytes)) {
		cc_result hit = cc_match(cache, next_ids, next_len, out, capacity);
		if (hit.tokens) {
			/* Validate hit.bytes of state in out, then resume at hit.tokens. */
		}
	}
	cc_destroy(cache);
}
```

A cache normally lives across requests. The [runnable Python example](../examples/prefix.py) calls the same functions through `build/libcontext.so`.

## Keys and capacity

A key consists of a 32-byte domain and an exact sequence of 1 to 1,048,576 unsigned 32-bit token IDs. Derive the domain from the model weights, tokenizer, PLE shard, position convention, layer layout, precision, engine revision, and trust boundary. Reusing a domain after a change can restore incompatible state.

`cc_create(slots, record_limit, domain)` accepts 1 to 1,024 slots and a record limit of 85 to 2,147,479,552 bytes. Allocate enough space for the complete record:

```text
record bytes = 80 + 4 * token count + payload bytes
```

The arena reserves one extra record for scratch space, metadata, and 4 MiB for peer token IDs. Linux allocates the anonymous pages on first use. A pending asynchronous read reserves another record.

## Lookups and writes

| Call | Result |
|---|---|
| `cc_put` | Copies a nonempty payload. Returns 1 on admission to RAM. Replaces an identical key or evicts the least recently used slot. |
| `cc_match` | Copies the payload of the longest complete saved prefix. Returns the token count and payload size. A miss or a short output buffer returns zero for both. |
| `cc_tier` | Reports the last match or export. 0 means miss, 1 means RAM, and 2 means the lookup loaded a file into RAM. |
| `cc_status` | Reports the persistence result after an admitted put or flush. A negative Linux error means the file write failed or durability is uncertain. A successful RAM admission still stands. |
| `cc_destroy` | Drains a pending worker, discards its result, and releases the cache. |

The engine can exclude the final token from the lookup to recompute logits. A match never returns a partial recurrent state.

## File storage

Call `cc_bind(cache, dirfd, files)` with a private directory descriptor and 1 to 1,024 file slots. Keep the slot count stable. Give each domain a dedicated directory with one writer. The caller owns the descriptor. Keep it open until you detach with `files = 0` or destroy the cache.

A successful put into RAM also attempts a synchronous write when a directory is bound. The writer creates a temporary file, calls `fsync`, renames the file, then calls `fsync` on the directory. A crash can leave a temporary file. The writer probes slots linearly and replaces the hash slot when the directory is full.

A lookup checks the file headers and token IDs for a longer match than the best RAM entry. It validates the selected record before copying it to RAM. A damaged record leaves the RAM result or a miss.

| Call | Behavior |
|---|---|
| `cc_prefetch` | Scans headers synchronously and asks Linux to read ahead. A successful hint does not guarantee residency. |
| `cc_schedule` | Processes spans in caller order until it reaches the budget of successful hints or runs out of spans. |
| `cc_submit` | Starts one worker per cache to read and verify a file. Returns 1 if started, 0 if busy or skipped. |
| `cc_complete` | Polls or waits for the worker. Returns the promoted token count, 0 for no promotion, or -11 while pending. |

Keep the default `SIGCHLD` handler and let the cache reap its worker. If another record enters RAM before the read completes, the cache discards the pending result. See [worker lifetime and the pipe protocol](../llm-asm/async.md).

## Record format

`cc_export` returns the whole record for a matching prefix. `cc_import` checks the record and admits it to RAM. To persist a resident record, call `cc_flush` with its exact key. A successful flush returns zero.

The 80-byte header contains `CTXASM01`, total bytes, token count, payload bytes, the 32-byte domain, a digest, and a reserved zero. All numeric header fields are little-endian unsigned 64-bit integers. The token IDs follow as little-endian unsigned 32-bit integers, then the opaque payload. The [digest](../src/record.inc) detects corruption. It does not authenticate the writer.

## Peer transfers

Use trusted peers on a protected connection. The caller handles identity, transport security, timeouts, and connection setup. Each connected blocking stream carries one query.

The client sends `CTXGET01`, a little-endian 64-bit token count, the 32-byte domain, and little-endian 32-bit token IDs. The server replies with one record or eight zero bytes for a miss.

| Function | Hit | Miss | Protocol or transport failure |
|---|---|---|---|
| `cc_serve` | 1 | 0 | -1 |
| `cc_fetch` | Number of prefix tokens admitted to RAM | 0 | -1 |

### The ctx-peer executable

`build/ctx-peer` opens a cache with eight file slots and the core record limit of `0x7ffff000` bytes. Each process reserves about 4 GiB of virtual memory for one RAM slot and scratch space. Actual memory use depends on record size.

Pass a dedicated directory on file descriptor 3. For `serve` and `fetch`, pass a connected stream on file descriptor 4. Write the binary domain to standard input, followed by the token IDs for `fetch` or `prefetch`. Close standard input to end the request.

| Command | Action |
|---|---|
| `build/ctx-peer serve` | Answer one query. |
| `build/ctx-peer fetch` | Fetch a matching record and persist it locally. |
| `build/ctx-peer prefetch` | Request local file readahead without a peer. |

Exit status 0 means success, 1 means a miss, and 2 means an error. See the [two-process example](../tests/test_context.py) and [engine migration test](../tests/test_pipeline.py).

## Scope

The cache uses its own record and peer protocols. It has no wire compatibility with MoRI, LMCache, or Mooncake. It does not provide RDMA, a distributed index, or transparent OS paging. The [UEFI module](../uefi/README.md) operates before boot services end.

Checkpoints do not extend the model's context limit. The [llm.asm adapter](../llm-asm/README.md) retains the engine's normal GPU allocation for active attention. See the [upstream MIT notice](../llm-asm/LICENSE.upstream) for the adapter patch.
