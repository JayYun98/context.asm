# Qwen4 checkpoint capacity and file prefetch

## Build

The adapter sizes records at startup. The installer applies the
[pipe extension](async.patch) and [parity fix](parity.patch) to the
disposable engine. Run from the context.asm root.

```sh
sh llm-asm/install.sh
make -B test integration
```

For the real disk engine, generate a fresh 32-byte [namespace](README.md#optional-disk-build).
Include the patch, adapter, any other engine edits, weights, tokenizer, PLE and run settings.
Rebuild with `make -B -C llm-asm Q4_DISK=1 all`. Use
`--serve-abi --no-mtp --context-cache` and pass a dedicated, trusted directory
as FD 3. Keep one writer per directory. The patch does not change the HTTP client.
Existing BEGIN/NEXT/CANCEL clients still get runtime sizing.

## Pipe commands

Keep the existing little-endian header `<IIQ` and one command outstanding.
Both commands return kind `0x1106`, the same request ID and one signed
little-endian 32-bit integer. They preserve the current decode.

| Command | Payload | Result |
| --- | --- | --- |
| PREFETCH `0x1004` | Next rendered UTF-8 prompt only, up to 131072 bytes | 1 started, 0 skipped or busy |
| POLL `0x1005` | Empty | -11 pending, positive promoted token count, 0 idle or no promotion |

After READY for A, send PREFETCH for B. Continue NEXT for A after the
prefetch reply. Optionally POLL before B. The first completed POLL consumes
the result. Send B's normal BEGIN with its full prompt, limit and temperature.
BEGIN waits for any outstanding worker, including a different prediction.
CANCEL ends decode only. READY reports the actual restored count after token,
chunk, payload and profile checks. Use greedy decoding for cache hits.

Submission tokenizes on the caller and forks one reader. The child scans
the directory, reads the best complete candidate, and verifies the namespace,
sizes, token prefix, EOF and digest. It uses a separate shared result mapping.
Only the parent installs the record, after reaping that child. POLL can spend
time copying a completed record into RAM. A miss or failed submission leaves
the usual RAM, synchronous disk and cold paths available. Writes still block.

## Native calls

`cc_submit(cache, ids, count)` takes a snapshot of the candidate token prefix.
Pass the maximum reusable prefix length, excluding any required suffix.
`cc_complete(cache, 0)` polls. A nonzero second argument waits. Return values
match the pipe commands. One owner calls the API. Leave SIGCHLD at its default
and let the cache reap its worker. An intervening install invalidates the
pending result. Rebind and destroy wait and discard. Existing `cc_prefetch`
and `cc_schedule` keep their readahead semantics.

## Capacity

Let F include the 24-byte adapter header, recurrent buffers and PLE history.
Let S be all K and V bytes per token. The adapter picks the largest whole
prefill chunk multiple N within max_seq and the core record ceiling:

```text
payload = F + N * S
record  = 80 + 4 * N + payload <= Q4_RECORD
```

The default ceiling is `0x7ffff000` bytes. A smaller NASM `-DQ4_RECORD=...`
caps it. Two RAM slots and one scratch record use the calculated record size.
DMA staging uses the payload size. A pending read maps one additional record.
No fitting chunk, invalid dimensions or a failed allocation disable reuse.
The Linux tests use simulated DMA. Compare every generated token against cold
execution on the target GPU before measuring oversize workloads.
