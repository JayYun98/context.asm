# Local checkpoint replay

The comparison measures the time to resume one complete prompt and verifies the continuation, one token at a time. All inference ran locally on CPU. The engine is llama.cpp. No external serving stack enters the comparison.

## Why exact prompt matching is the default

An earlier build passed every A/B/A/A replay and still produced a wrong answer on another extension. Request 29 of its first pressure trace reused 37 tokens of B. The 60th greedy ID was **304 instead of 322** on Stories15M. The full result was discarded. A two-request [regression test](../../llama-cpp/test_paged_driver.py) uses the same B and D inputs.

The divergence reproduced with v1 and paged state. It also reproduced with **no cache and no serialization** when a 186-token prefill was split into 37, 148 and 1 tokens. The unsplit call and a 185 + 1 split agreed in that test. A byte-for-byte correct checkpoint does not guarantee numerically identical inference across batch shapes.

The [current driver](../../llama-cpp/main.cpp) keeps all 512 microbatch slots for the control and the default. It saves the entire prompt's state and next-token logits before the first greedy selection, and only restores an exact key. The `chunk32` option keeps prefix reuse for extensions. Both the control and the cache use 32-token microbatches in that profile. Both policies passed B → D, the immediate repeat and the new-process replay in the regression test. No expected token or input was removed.

## Contiguous RAM reads

These two development builds used the same prompt policies as each other. The default for Stories and Mamba changed after the second run. This section isolates the earlier RAM optimization; the final build's timings are below.

The first implementation assembled even a fully resident record into a second buffer. On Qwen3.5 the first A state occupies 349 distinct 64 KiB pages. On a consecutive run in RAM, the adapter now borrows a read-only view of the pages directly. Noncontiguous, mixed and mirrored records still go through the assembly path.

On the immediate repeat, the median Qwen3.5 TTFT changed from 8.029 ms (7.117 to 9.119) to 1.534 ms (1.356 to 1.652). The second build's v1 RAM measurement was 1.550 ms (1.403 to 2.125). The new timings overlap. For the session switch, the paged RAM median changed from 11.017 ms to 3.491 ms. The runs were sequential. Compare each build with its own v1 and cache-off controls.

[First pass](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/before/timing) · [First pass IDs](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/before/receipts) · [Second pass](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/borrow/timing) · [Second pass IDs](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/borrow/receipts) · [Borrow change](../../paged/store.c) · [Decision record](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/decisions.tsv)

The separate [32 MiB test](residency.c) checks one word after each of 64 lookups. It isolates construction of a borrowed view. It does not consume a whole tensor. The median of three totals per build changed from 640,756 to 102 µs. The real model still copies data into engine memory.

## What the numbers measure

- Host: Apple M5 Pro, macOS 26.4. Docker ran Linux x86-64 through translation, kernel `6.12.54-linuxkit`. GCC 13.3, NASM 2.16.01 and Python 3.12.3. The benchmark container had no external network. This was a local CPU run.
- Engine: llama.cpp `4fd791031e645eb8627aeac5fcc720a0826fe276`, Release, one CPU thread, 512 positions, batch size 512, GPU layers 0, greedy sampling for 64 steps including end tokens. `n_ubatch` was 512 except in the explicit 32-token profile. Each report pins its binary, model and [input set](../../tools/ctx_workload.py) by SHA-256.
- Inputs: A is a story about Lily and a paper boat. B is an unrelated story about a baker. X extends A. The [engine check](../../docs/certification.md) runs 26 requests per profile. It includes a peer transfer over loopback, v1 migration and a deliberately corrupted page. Those requests do not enter the paired timing sample.
- [Timing](benchmark.py): six rotations, one per starting mode. Each mode starts a new process and a new directory for A, B, A, A. After the paged group, a fresh process reads A again from that directory. Every request must match all IDs in a cache-off run with the same prefill policy. The three default profiles also check the original executable's unsplit control. The 32-token profile uses its own control.
- `TTFT` runs from context reset to selection of the first token. It includes any restore, remaining prefill, checkpoint write and next-read submission. `Request` ends at the 64th selection. Decode rate is `63 / (request seconds - TTFT seconds)`. Separate wall times include process startup, model loading, model hashing for cache-enabled runs, tokenization, JSON and exit. The restart group has one prompt. Every other group has four.
- File means a local file read. Linux can serve it from the OS page cache. Docker rejected `io_uring_setup` with `ENOSYS`, so the timed lookahead used the child reader. Separate Linux VM runs exercised the real ring. These results do not measure physical NVMe throughput.

| Table label | Request and configuration |
|---|---|
| off | Third A/B/A/A request without a cache. |
| v1 cold, paged cold | First A, including a synchronous write. |
| v1 file, v1 RAM | Third and fourth requests with the contiguous adapter. B evicts A from its one RAM slot. |
| paged RAM, repeat | Third and fourth requests with 128 MiB of retained pages and 8 keys. |
| file | Third request with no retained pages. |
| mixed | Fourth request with one 64 KiB page retained and all other pages read from file. |
| ahead | Third request. Budget fits the larger of A and B. Submit A during B and complete the read before restoring A. |
| restart | Single A in a new process, after the RAM group exits. |

The third request returns to A. The fourth is the immediate repeat. v1 and paged modes use different RAM policies. Compare matching tiers when isolating the cost of a lookup. The two candidate implementations use the same budgets within each mode.

## Prefix extension

The [four profiles used for timing](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/receipts) plus [two additional prefix checks](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/prefix) cover both policies on all three models. Across these six certification runs, 156 requests included 99 restores. **6,336 of 6,336 IDs** after restore matched the corresponding cache-off controls. This includes the file, peer, conversion, prefetch and recovery tests. It excludes the separate timing and pressure workloads.

A is the initial prompt. X adds dialogue to A. In exact mode the first X is a cold request. In `chunk32` the engine reuses the longest previously saved aligned prefix and evaluates the rest. The new checkpoint can include more chunks, as it did for Stories15M.

| Model | X tokens | Reused on first X | Reused on X after restart | Evaluated after restart |
|---|---:|---:|---:|---:|
| Stories15M | 161 | 128 | 160 | 1 |
| Mamba 130M | 153 | 128 | 128 | 25 |
| Qwen3.5 0.8B | 153 | 128 | 128 | 25 |

The control and both caches must use the same policy. A match in this table is a token-by-token comparison within that profile. It makes no claim that changing the engine's microbatch size preserves the logits.

## Timed replays

In six rotations per profile, **600 requests produced 38,400 IDs**. All matched the corresponding control. This includes **264 restored requests and 16,896 restored IDs**. Of the six certification runs above, four supplied the controls for this timing comparison. These counts refer to repeated observations of the same prompts.

On Qwen3.5, returning to A took a median 3.55 ms to the first token in RAM. A fresh process took 17.06 ms to the first token after loading the model, and 9.639 s for startup, inference and exit. The full request in an already running process went from 12.97 s with no cache to 6.68 s on the RAM hit. Prompt reuse saves prefill work. The next 63 tokens still require decoding.

[Raw timings and continuations](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/timing) · [Per-profile controls](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/receipts) · [Offline verifier](report.py)

- Executable (source at `be18178`): `18b7e0ae5e3d30693be6b58fea556201c4b054f985f12051912e7974a1b48e8f`.
- Original adapter (source at `5d0cdae`): `2ee7992fc448ebc76af5a91e918b17fa74337343523bf0f11a29cd63b932a36b`.

The summary shows prompt tokens reused out of all input tokens, median TTFT in ms and decode speed in tokens/s. The per-profile tables include min and max TTFT across the six rotations.

| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |
|---|---:|---:|---:|---:|---:|---:|
| Stories15M Q8_0 | 142/142 | 117.08 | 1.74 | 2.33 | 3.69 | 332.74 / 333.45 |
| Mamba 130M F16 | 135/135 | 1,255.15 | 1.52 | 2.29 | 3.99 | 67.32 / 68.63 |
| Qwen3.5 0.8B Q4_K_M | 135/135 | 6,452.28 | 3.55 | 8.61 | 17.06 | 9.80 / 9.44 |
| Qwen3.5 0.8B Q4_K_M, chunk32 | 128/135 | 6,492.11 | 471.90 | 482.39 | 499.95 | 9.83 / 9.75 |

### Stories15M Q8_0

| Access | TTFT ms | Min to max | Decode tok/s | Request ms |
|---|---:|---:|---:|---:|
| off | 117.077 | 115.414 to 120.230 | 332.74 | 307.52 |
| v1 cold | 141.290 | 133.595 to 163.505 | 329.12 | 333.18 |
| paged cold | 142.251 | 137.915 to 151.528 | 329.50 | 331.22 |
| v1 file | 2.427 | 2.278 to 3.122 | 324.03 | 196.95 |
| v1 RAM | 0.274 | 0.251 to 0.392 | 327.34 | 192.75 |
| paged RAM | 1.736 | 1.676 to 2.156 | 333.45 | 190.90 |
| repeat | 0.263 | 0.243 to 0.278 | 338.18 | 186.55 |
| file | 2.330 | 2.085 to 3.044 | 337.80 | 189.07 |
| mixed | 0.653 | 0.593 to 0.698 | 341.66 | 185.02 |
| ahead | 2.347 | 2.213 to 2.753 | 333.82 | 191.29 |
| restart | 3.694 | 3.582 to 4.376 | 319.07 | 201.03 |

Median process wall time (s): off 1.259, v1 1.195, paged 1.192, file 1.172, mixed 1.177, ahead 1.179, restart 0.449

### Mamba 130M F16

| Access | TTFT ms | Min to max | Decode tok/s | Request ms |
|---|---:|---:|---:|---:|
| off | 1,255.147 | 1,242.798 to 1,332.403 | 67.32 | 2,185.08 |
| v1 cold | 1,290.300 | 1,266.064 to 1,335.446 | 70.29 | 2,188.20 |
| paged cold | 1,285.770 | 1,262.021 to 1,322.577 | 70.72 | 2,180.11 |
| v1 file | 3.151 | 2.988 to 3.442 | 70.01 | 903.10 |
| v1 RAM | 0.260 | 0.249 to 0.293 | 69.51 | 906.62 |
| paged RAM | 1.518 | 1.409 to 1.637 | 68.63 | 920.01 |
| repeat | 0.258 | 0.227 to 0.524 | 68.64 | 918.81 |
| file | 2.292 | 2.171 to 2.452 | 69.07 | 914.35 |
| mixed | 1.006 | 0.806 to 1.194 | 70.23 | 897.96 |
| ahead | 1.924 | 1.758 to 4.896 | 67.53 | 934.89 |
| restart | 3.992 | 3.765 to 4.316 | 68.07 | 929.55 |

Median process wall time (s): off 8.043, v1 6.749, paged 6.794, file 6.897, mixed 6.952, ahead 6.865, restart 2.445

### Qwen3.5 0.8B Q4_K_M

| Access | TTFT ms | Min to max | Decode tok/s | Request ms |
|---|---:|---:|---:|---:|
| off | 6,452.278 | 6,282.677 to 7,082.627 | 9.80 | 12,974.47 |
| v1 cold | 6,568.648 | 6,443.919 to 7,137.727 | 9.65 | 13,122.68 |
| paged cold | 6,591.244 | 6,396.913 to 7,064.090 | 9.59 | 13,186.61 |
| v1 file | 16.154 | 14.384 to 17.561 | 9.61 | 6,569.06 |
| v1 RAM | 1.560 | 1.509 to 1.846 | 9.74 | 6,472.74 |
| paged RAM | 3.553 | 3.387 to 3.759 | 9.44 | 6,678.32 |
| repeat | 1.628 | 1.518 to 1.904 | 9.51 | 6,627.70 |
| file | 8.610 | 8.254 to 10.979 | 9.76 | 6,462.16 |
| mixed | 7.790 | 6.648 to 9.841 | 9.41 | 6,704.85 |
| ahead | 4.797 | 4.269 to 6.227 | 9.29 | 6,787.52 |
| restart | 17.060 | 16.396 to 18.996 | 9.65 | 6,543.45 |

Median process wall time (s): off 48.144, v1 37.945, paged 38.232, file 38.068, mixed 38.576, ahead 38.197, restart 9.639

### Qwen3.5 0.8B Q4_K_M, chunk32

| Access | TTFT ms | Min to max | Decode tok/s | Request ms |
|---|---:|---:|---:|---:|
| off | 6,492.106 | 6,263.108 to 6,745.163 | 9.83 | 12,920.18 |
| v1 cold | 6,591.970 | 6,457.892 to 6,948.644 | 9.70 | 13,161.97 |
| paged cold | 6,542.202 | 6,493.945 to 7,302.777 | 9.76 | 13,004.29 |
| v1 file | 486.643 | 475.344 to 529.256 | 9.70 | 6,979.27 |
| v1 RAM | 471.773 | 452.269 to 501.638 | 9.71 | 6,959.38 |
| paged RAM | 471.904 | 462.503 to 522.987 | 9.75 | 6,961.16 |
| repeat | 478.742 | 458.158 to 494.676 | 9.86 | 6,865.94 |
| file | 482.388 | 466.093 to 525.694 | 9.70 | 6,968.43 |
| mixed | 471.659 | 468.222 to 642.313 | 9.60 | 7,030.26 |
| ahead | 497.796 | 465.443 to 585.029 | 9.56 | 7,058.05 |
| restart | 499.948 | 484.685 to 524.822 | 9.81 | 6,914.46 |

Median process wall time (s): off 47.696, v1 38.558, paged 38.106, file 38.161, mixed 38.600, ahead 39.066, restart 9.955

## Where first-token time went

A [separate link](probe.mk) wraps the engine and page-store calls with [clocks](probe.c). These are **individual samples**, not the six-run medians above. Each sample still has to produce all 64 control IDs. Times in milliseconds for Qwen3.5 at its full prompt boundary:

| Request | TTFT | Prefill | Clear | Restore | Serialize | Hash | File read | Publish | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cold | 7340.85 | 7296.29 | 0.56 | 0 | 2.62 | 1.45 | 0 | 29.98 | 9.95 |
| File | 9.77 | 0 | 0.56 | 2.50 | 0 | 1.68 | 4.20 | 0 | 0.83 |
| Reopen | 19.37 | 0 | 0.60 | 3.55 | 0 | 2.44 | 4.75 | 0 | 8.04 |
| RAM | 1.58 | 0 | 0.55 | 0.72 | 0 | 0 | 0 | 0 | 0.31 |

`File` reads A after the first write with RAM retention disabled. `Reopen` is the first request in a second process with a 128 MiB resident budget. `RAM` is the next request. The read column excludes the page hash. Publish covers the catalog commit. Other is the residual, including work outside these wrappers such as memory copies and sampling. Values are rounded independently. The [diagnostic files](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/probe) contain the raw nanoseconds for each model and profile.

## How much does a shared prompt save?

Four inputs share A and differ in one word: `the red dog`, `the blue dog`, `the black dog` and `the white dog`. They have equal token counts within each model. Each checkpoint was captured independently with the default policy. The [sizing run](sharing.py) compared the output of `ctx estimate` with actual stores at each geometry, checked the hashes of all four records and restarted the engine with no retained RAM. All **36 file restores** reproduced the corresponding 64 cache-off IDs.

Each cell is live page capacity in bytes plus the catalog file length. In parentheses, a positive number is space saved relative to the serialized payloads alone. A negative number means the catalog and page padding cost more than sharing saved. Filesystem allocation, free slots left by eviction and transient writes are outside this comparison.

| Model | Original bytes | 4 KiB | 64 KiB | 256 KiB |
|---|---:|---:|---:|---:|
| Stories15M Q8_0 | 4,528,752 | 1,744,680 (+61.48%) | 4,132,456 (+8.75%) | 5,245,736 (-15.83%) |
| Mamba 130M F16 | 12,013,680 | 12,075,240 (-0.51%) | 12,063,976 (-0.42%) | 12,586,088 (-4.76%) |
| Qwen3.5 0.8B Q4_K_M | 91,577,872 | 87,080,680 (+4.91%) | 89,022,696 (+2.79%) | 92,282,728 (-0.77%) |

At 4 KiB, Stories saves most of its payload. Mamba shares no pages between keys even with this small edit. Qwen3.5 shares 1,188 pages at 4 KiB and none at 256 KiB. A common text prefix does not guarantee shared bytes. Use `tools/ctx estimate DIRECTORY` on a closed store before [repacking it](../../docs/paged.md#inspect-and-migrate). The best size for disk space may cost more I/O operations.

[Raw sizing runs with IDs and catalog estimates](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/sharing)

## Can a child survive eviction of its parent?

The [fork replay](branch.py) used the red and blue prompts from the sizing run. It captured each in an independent store and compared the serialized payloads at 4 KiB boundaries. The red store had **one slot and no retained RAM**. `cc_fork` applied the changed pages from blue and evicted red. After closing the store, the exported blue record matched the complete independent blue record byte for byte. A new process then loaded the child from file. All 192 generated IDs matched the corresponding cache-off controls.

| Model | Pages edited | New capture, bytes | Fork, bytes | Data writes saved |
|---|---:|---:|---:|---:|
| Stories15M | 48 / 277 | 1,132,188 | 194,204 | 82.85% |
| Mamba 130M | 734 / 734 | 3,003,420 | 3,003,420 | 0% |
| Qwen3.5 0.8B | 5,194 / 5,590 | 22,894,468 | 21,272,452 | 7.08% |

These are the page data bytes submitted to the file, excluding catalog updates and filesystem overhead. Each fork reused unedited references and replaced changed pages in full. No parent payload reads occurred **inside the fork**. This test reads both full states to discover edits and pays for both prefills. An engine that already tracks dirty pages can supply those ranges directly. The numbers measure incremental writes, not a generation speedup.

[Branch receipts](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/branch) · [Using a branch in Python and Rust](../../docs/paged.md#create-a-branch)

## Local runtime and device checks

The [runtime manifest](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/runtime.sha256) identifies the driver and its four shared libraries. We copied this [runtime bundle](../../llama-cpp/README.md#reuse-a-build-with-docker) out of the build container. A local Docker run on macOS used the host GGUF files and a fresh cache for each model. A, A, then A in a second container produced `cold → ram → file` in all three tests. All 576 generated IDs matched the same model's cache-off reference. A deliberately incorrect checksum stopped the launcher.

The [Metal replay](../../tests/metal/README.md) copied an entire checkpoint through a private Apple M5 Pro Metal buffer. It verified the exported record byte for byte, then restored it in a new Linux CPU inference process. [All 192 IDs matched](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/metal.json).

| Model | Pages each way | Payload bytes each way | Exported v1 record bytes |
|---|---:|---:|---:|
| Stories15M | 17 | 1,111,416 | 1,112,064 |
| Mamba 130M | 46 | 3,003,420 | 3,004,040 |
| Qwen3.5 0.8B | 349 | 22,857,532 | 22,858,152 |

The Mac uses unified memory. This test checks the device callbacks, page transfers and the recovered state. All token generation in this report ran on CPU. The [llm.asm overlay](../../llm-asm/README.md#use-the-page-store) has separate simulated-device integration coverage.

## Checkpoint churn and restarts

The [pressure runner](endurance.py) limits each store to two keys. A seeded stream switches between A, B, X and D. Each pair of processes shares a fresh directory, finishes on A and must restore A from the file after restart. One process uses lookahead. The other does not. File data lives on tmpfs for this phase. Large wall-clock gaps, OS scheduling and other local work can affect individual latency samples. Use the six balanced rotations above for the speed comparison.

- Each rotation runs Stories15M for 512 requests per process, Mamba for 128, and both Qwen3.5 profiles for 32 each. Page sizes are 4, 16, 64 and 256 KiB. RAM budgets are zero, one page, one reference checkpoint, and three reference checkpoints capped at 64 MiB. The live storage limit is 64 MiB. Staging can use up to one additional 32 MiB record.
- Every response is compared with cache-off IDs and text. A digest over the prompt tags and all generated IDs records each complete stream. The [compressed trace](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/pressure.json.gz) also includes per-request timings, restore lengths, final counters, sampled RSS and the extra control for D. The verifier reconstructs the expected digests from independent outputs. It needs no GGUF.
- `miss` means no reuse. `target` means reaching the chosen checkpoint boundary. In `chunk32` that still leaves 1 to 32 tokens for fresh logits. `partial` means a shorter prefix was available. For example, D can borrow 32 tokens from B and still require 143 tokens of prefill. Mixing these hits with full-boundary hits hides the cause of long first-token delays.
- Latency percentiles use nearest rank across all requests in each group. The token column is the range still evaluated. A small group can have the same p95, p99 and maximum.

### Measured results

Across 77 fresh directories and 154 processes, **1,777,664 of 1,777,664 generated IDs matched** in 27,776 requests. This includes 1,094,912 IDs after 17,108 successful restores and 2,911 requests that read from both file and RAM. We recorded 10,586 evictions, 156,113 asynchronous page reads by the worker and 0 rejected states. The separate corruption checks deliberately cause rejections.

Every profile covered all 16 combinations of page size and resident RAM, each with lookahead both enabled and disabled. Elapsed time across the two collector segments was 34,340.9 seconds. Requests accounted for 32,498.7 seconds. The second measure excludes initialization and gaps between requests. We observed a long gap in pair 16 and stopped counting elapsed time alone as sufficient evidence. The collector restart after pair 22 is described [below](#resume-an-interrupted-pressure-run).

The engine reused 2,017,837 of 3,350,190 prompt tokens (60.23%). All 72 partial hits were on the D extension in `chunk32`. They left 143 tokens to compute. These are the time-to-first-token distributions by tier and amount of work recovered:

| Profile | Source | Coverage | Requests | Tokens left | p50 ms | p95 ms | p99 ms |
|---|---|---|---:|---:|---:|---:|---:|
| mamba | cold | miss | 1,950 | 35 to 177 | 1,313.362 | 1,984.209 | 2,635.502 |
| mamba | file | target | 1,282 | 0 | 0.966 | 2.629 | 3.971 |
| mamba | mixed | target | 432 | 0 | 0.863 | 1.582 | 2.963 |
| mamba | ram | target | 1,200 | 0 | 1.015 | 1.495 | 2.144 |
| qwen35 | cold | miss | 497 | 34 to 175 | 6,641.184 | 9,127.453 | 10,703.787 |
| qwen35 | file | target | 297 | 0 | 5.465 | 13.678 | 22.430 |
| qwen35 | mixed | target | 147 | 0 | 6.829 | 19.307 | 24.904 |
| qwen35 | ram | target | 275 | 0 | 7.454 | 9.896 | 15.008 |
| qwen35-chunk | cold | miss | 174 | 34 to 153 | 5,932.531 | 8,619.064 | 17,227.749 |
| qwen35-chunk | file | partial | 41 | 143 | 6,660.599 | 8,206.335 | 8,527.016 |
| qwen35-chunk | file | target | 381 | 2 to 25 | 456.278 | 1,364.253 | 1,606.025 |
| qwen35-chunk | mixed | partial | 3 | 143 | 6,984.358 | 8,556.291 | 8,556.291 |
| qwen35-chunk | mixed | target | 182 | 2 to 25 | 477.042 | 1,461.976 | 1,641.619 |
| qwen35-chunk | ram | partial | 28 | 143 | 6,951.451 | 20,662.739 | 22,895.660 |
| qwen35-chunk | ram | target | 407 | 2 to 25 | 479.017 | 1,639.768 | 2,208.027 |
| stories | cold | miss | 8,047 | 38 to 186 | 119.529 | 175.732 | 214.456 |
| stories | file | target | 5,138 | 0 | 0.505 | 1.252 | 2.777 |
| stories | mixed | target | 2,147 | 0 | 0.511 | 1.264 | 2.812 |
| stories | ram | target | 5,148 | 0 | 0.529 | 1.341 | 1.878 |

## Reproduce the comparison

From a [Git checkout with history](../README.md#verify-the-recorded-runs), recheck the saved reports with Make and Python 3.9 or newer. No native library, model download or accelerator is needed for this step.

```sh
make test-report
```

`make test-report` runs the six offline checks and `report.py --check-docs --full-grid --request-seconds 32400`. It also requires the historical comparisons and Metal receipts. It checks the driver hash in [runtime.sha256](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/runtime.sha256) and compares the [engine article](../../docs/inside/engines.md#what-the-timing-table-measures) and detailed timing tables with the saved traces. For your own measurements omit `--check-docs` and pass the new results directory.

For a live run, use Linux x86-64. [Build the pinned llama.cpp adapter and fetch Stories15M](../../llama-cpp/README.md). Fetch two more GGUFs and check their digests. Keep the libraries and models immutable throughout the run.

```sh
curl -fL 'https://huggingface.co/Felladrin/gguf-mamba-130m-hf/resolve/83ef2222e1a0437d26bda213537afc195a53b3ad/mamba-130m-hf.F16.gguf' -o build/mamba.gguf
echo '273eb6ebe11a68649e1168455cbdf28533674dddc36223f3b3ef8e369e2d713c  build/mamba.gguf' | sha256sum -c -
curl -fL 'https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/6ab461498e2023f6e3c1baea90a8f0fe38ab64d0/Qwen3.5-0.8B-Q4_K_M.gguf' -o build/qwen35.gguf
echo 'bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517  build/qwen35.gguf' | sha256sum -c -
```

The optional diagnostic build wraps function calls with clocks. The old adapter uses the same four engine libraries and independent, unsplit prefill. Build both with the existing engine directory. Choose an unused directory for the baseline.

```sh
make paged
make -C llama-cpp -f Makefile -f ../benchmarks/prompts/probe.mk probe
mkdir build/before
git archive 5d0cdae | tar -xf - -C build/before
make -C build/before build/libcontext.a
make -C build/before/llama-cpp LLAMA_SRC="$PWD/build/llama" \
  LLAMA_BUILD="$PWD/build/llama-cpu" ../build/ctx-llama
```

Use a new output directory for each run. The example uses a writable tmpfs with at least 256 MiB available for the pressure phase. Set `--scratch` to a different directory if needed. The paired measurements and diagnostic runs use the usual temporary directory. No command rents a machine.

```sh
python3 -B benchmarks/prompts/run.py build/replay \
  --baseline build/before/build/ctx-llama \
  --models build/stories.gguf build/mamba.gguf build/qwen35.gguf \
  --request-seconds 32400 --full-grid --scratch /dev/shm
python3 -B benchmarks/prompts/report.py build/replay --request-seconds 32400 --full-grid
```

`--seconds` sets the minimum elapsed pressure time. `--request-seconds` counts only the sum of durations measured between context reset and the last token, excluding model startup and gaps between requests. `--full-grid` requires 16 page and RAM combinations per profile, each with and without lookahead. Omit all three options for a single rotation. For a shorter check of a single model run `tools/ctx certify build/ctx-llama build/stories.gguf`. The optional [Metal test](../../tests/metal/README.md) has its own macOS runner.

### Resume an interrupted pressure run

The runner atomically publishes each completed process pair. If the pressure phase stops after at least one pair, use the existing receipts and choose a **new** trace filename. The collector checks the executable, weights, inputs, schedule and recorded streams. It regenerates the controls before starting another fresh directory. Time between the two collectors is excluded. Limits are cumulative.

```sh
python3 -B benchmarks/prompts/endurance.py build/continued.json.gz \
  --resume-from build/replay/pressure.json.gz --receipts build/replay/receipts \
  --binary build/ctx-llama --models build/stories.gguf build/mamba.gguf build/qwen35.gguf \
  --request-seconds 32400 --full-grid --scratch /dev/shm
python3 -B benchmarks/prompts/report.py build/replay \
  --pressure build/continued.json.gz --request-seconds 32400 --full-grid
```

The main collector stopped after 22 completed pairs when Docker Desktop closed. We verified the previous records and reran the controls in a new container with the same executable, linked libraries and model digests. The new container limited CPU to one core and memory to 2 GiB. It continued with the next fresh pair. The pressure results combine both segments. They are not an uninterrupted uptime measurement.

Our [independent continuation](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/resumed.json.gz) resumed after 20 pairs. For the next 1,024 requests it reproduced the same 65,536 IDs, cache counters, source, reuse length and prefetch results as the original pair. That second execution is excluded from all totals.
