# Returning to a previous prompt on CPU

A middle edit lets the 32-token checkpoint save work. Its median TTFT
fell from 92.87 ms to 74.31 ms. Across **all ten requests**, adding
that cut to the last-cut policy reduced median generation time by just
6.27 ms and increased p95 TTFT by 4.08 ms. Keep it optional.

## What ran

Use the [pinned Stories15M Q8_0 model and CPU build](../prompts/REPORT.md)
with llama.cpp `4fd791031e645eb8627aeac5fcc720a0826fe276`.
Apple M5 Pro, Linux x86-64 via Rosetta in a local VM, one inference
thread, CPU only, 512 context, chunk32, 16 greedy IDs per request.
[Runner](run.py) · [prompt text](../../tools/ctx_workload.py).

```sh
python3 -B benchmarks/switch/run.py build/switch.jsonl --run build/ctx-llama build/stories.gguf --trials 10
python3 -B benchmarks/switch/run.py build/switch.jsonl
```

Each trial rotates the order of five profiles. Each profile starts with a
fresh directory. Run A, A, unrelated B, A, extension X, middle edit M,
early edit E, A. Exit. Start a new worker on the same directory for A, X.
M changes “wooden” to “blue”. E prepends “Tree ”. The 10 requests have
1,355 prompt tokens. Every ID on the four cached profiles matched the
corresponding control: **6,400/6,400**. All reported hit positions and
tiers matched expectations. Seven evictions per one-slot trace.

| Policy | Tokens restored | Sum generation ms | Wall ms | TTFT p50 / p95 ms | Capture ms | Read / written bytes |
|---|---:|---:|---:|---:|---:|---:|
| Off | 0 | 1,136.88 | 1,302.97 | 87.65 / 99.83 | 0 | 0 / 0 |
| One slot | 512 | 881.41 | 1,233.49 | 64.79 / 104.35 | 41.32 | 886,448 / 6,870,016 |
| Last cut | 800 | 684.09 | 1,028.98 | 24.06 / 104.13 | 23.95 | 1,994,464 / 3,989,104 |
| Extra cut at 32 | 832 | 677.81 | 1,022.35 | 24.34 / 108.21 | 35.18 | 1,994,464 / 4,432,592 |
| Extra cut, file only | 832 | 677.87 | 1,020.75 | 24.12 / 108.16 | 34.22 | 5,762,000 / 4,432,592 |

Generation is the sum from reset/lookup through the last greedy choice,
including writes on misses. Wall time also includes two launches, model
loading, hashing where enabled, tokenization and output. Table entries
are medians over ten traces, except TTFT over each profile's 100 requests
(median and nearest-rank p95). Read/write values count page payloads,
excluding catalog I/O. File reads can hit the OS cache. This test does
not measure physical NVMe, GPU time or a competing engine.

One slot and last cut use the last safe multiple of 32. Extra-cut profiles
also request 32 and use the [example prices](../../llama-cpp/README.md#price-restores-and-save-intermediate-cuts).
These illustrative prices accept every new candidate. The file-only
profile retains zero pages in RAM. Other profiles allow 64 MiB. Eight slots
unless specified, 64 KiB pages, worker I/O. The middle edit alone benefits
from the extra cut. It is faster to skip a save when that prefix never returns.
Ten traces are too few to establish a general tail-latency advantage.

## Publishing multiple cuts together

Repeat the same two-worker workload with the same model. Compare individual
saves to `--batch-bytes 8388608`, rotating and reversing the order of the
two cached profiles and the cold control. This is a separate paired run.

```sh
python3 -B benchmarks/switch/run.py build/groups.jsonl --run build/ctx-llama build/stories.gguf --grouped --trials 18
```

| 18 traces per profile | Publications | Capture ms | Generation ms | Wall ms | TTFT p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| Off | 0 | 0 | 1,165.14 | 1,331.17 | 92.99 / 123.86 |
| Individual | 7 | 34.66 | 682.81 | 1,031.47 | 25.15 / 111.50 |
| Grouped | 5 | 26.53 | 679.84 | 1,028.29 | 25.70 / 108.52 |

Both paths saved the same seven cuts, restored 832 tokens per trace, read
1,994,464 bytes and wrote 4,432,592 bytes. All 5,760 cached IDs matched
their cold controls. Grouping reduced capture time in 16/18 pairs (median
paired saving 6.60 ms). Generation improved in 10/18 pairs. The evidence
supports fewer publications and lower save cost here; the total latency
difference is small and noisy. Additional staging consumes transient RAM.
