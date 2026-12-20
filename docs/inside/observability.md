# How to tell whether a cache hit saved work

A dashboard shows a 50% hit rate. Did the last request reuse half its prompt? Did it skip all prefill? Did anything reach disk? That percentage alone cannot answer any of those questions.

Try the recorded four-request run from a [Git checkout with history](../../benchmarks/README.md#verify-the-recorded-runs) with Make and Python 3.9+. You do not need the model:

```sh
make benchmark-data
tools/ctx top build/recorded/p21-p28/demo.stats.json --once
```

The snapshot age changes. The numbers below come from the [recorded JSON](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/demo.stats.json).

```text
#4  ram   18/18 reused   0 evaluated
TTFT 0.20 ms    Lookup 0.15 ms    Decode 307.6 tok/s

Hits     2/4    RAM 2    File 0    Device 0    Mixed 0
Saved    2 checkpoints    8/8 unique pages    0 evicted
Reuse    36 tokens    0 prefetched this request
File     0 B read    453 KiB written
```

## Read the top and bottom separately

The [driver](../../llama-cpp/driver.cpp) publishes a snapshot after a request when you enable `--paged --stats`. The [terminal view](../../tools/ctx_top.py) combines the last request with cumulative counters.

Request four reused all 18 prompt positions. Across the whole run, requests one and two had missed. The two later hits each reused 18 tokens. That explains the total of 36. The eight references point to eight distinct pages, so the cache avoided prefill even though deduplication saved no page bodies.

The two admissions also wrote 464,136 bytes of page data. No subsequent request needed a file read because the data was still resident. A file hit would describe where the library found bytes, not whether a drive physically read them. The kernel can supply data from its own cache.

## Establish that the answer stayed the same

A worker can silently reject a checkpoint and recompute the entire prompt. The final answer might look perfect. A worker can also restore all expected bytes but choose a different next token. One test needs to catch both.

Run this on a saved [Stories15M report](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/receipts/stories.json):

```sh
tools/ctx check build/recorded/p21-p28/receipts/stories.json
```

The [verifier](../../tools/ctx_cert.py) checks the expected source, restored positions and byte counts, then compares every generated ID and the decoded text with the reference. It also checks timing consistency. A single matching first token does not establish parity for the remaining 63. For a new executable, use [`ctx certify`](../certification.md#run-the-gate) to collect the report first.

## Pick the tool that owns the question

Use `ctx sessions` to see whether a named generation is running, paused or pinned as a snapshot. Its [terminal panel](../../tools/ctx_watch.py) shows names and counts without displaying prompts. Use `ctx top` for a live prompt worker. In your own engine, [`cc_metrics_read`](../../paged.h) exposes tier hits, rejections, evictions and transfer counters.

Close the writer before examining a store offline. [`ctx inspect`](../../tools/ctx_admin.py) can list a paged catalog without reading every payload. `ctx verify` reads the records. If file space is the issue, compare logical payload size, live unique pages and allocated filesystem blocks before choosing a new layout. [Estimate and migrate](pages.md#estimate-before-you-repack) into a fresh directory so the original remains available.

---

[Previous: Engine integrations](engines.md) · [All articles](../README.md#how-it-works) · [Next: Experimental modules](experiments.md)
