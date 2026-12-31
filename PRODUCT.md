# Inference state beyond GPU memory

**Your engine defines the state. context.asm manages where it lives.**

context.asm is an embedded inference state management library for LLM engines.
Its first target is a developer switching between several long prompts on one GPU.
The library earns its place if returning to a project takes less total work than
using the engine's resident cache alone, including the cost of saving prompts
that never return.

## The first workload

A coding assistant opens project A, works on B, then returns to A with a new
question. The engine should use its resident prefix whenever that already solves
the request. When B has displaced A, the assistant may still have a compatible
checkpoint in RAM or a local file. Restoring A makes sense only if reading it,
checking it, transferring it and evaluating the remaining prompt is cheaper than
prefilling the prompt again.

| Need | What the engine supplies | What the library supplies |
|---|---|---|
| Reuse | Tokens and a safe execution boundary | A matching, complete checkpoint |
| Offload | A snapshot of the required state | Bounded host and file storage, optional device mirrors |
| Persist | A stable compatibility domain | Committed records that a compatible process can reopen |
| Verify | A cold control and a way to observe a real hit | Record checks and [adapter replay tools](docs/certification.md) |

The [NASM core](docs/cache.md) has no external runtime dependencies and needs
no daemon. The optional [page store](docs/paged.md) adds freestanding C.
Bindings, GPU adapters and network transports have their own build requirements.
An engine with one resident dialogue may be best served by its native cache.

## Where the boundary belongs

The key is a domain and exact token IDs. The engine defines the payload and
which boundaries are safe. Changing model weights, tokenizer, layout or execution
profile requires a compatible domain. A common C ABI does not make two different
engines' snapshots interchangeable.

The [Qwen4 adapter](llm-asm/README.md) captures growing attention K/V, fixed
convolution and SSM buffers, PLE history, position and execution metadata. In the
[recorded FP16 run](benchmarks/qwen4/REPORT.md), the GPU bytes compared at each
of three cuts fit 63.09375 MiB plus 20 KiB per restored token. That model-specific
relationship excludes the file envelope. A library that assumes every byte
belongs to one token misses the fixed part.

Keep the opaque record path. Where an engine knows more, allow it to describe
unchanged ranges, appended K/V and replaced recurrent state. Never infer the
recurrent state at position 2,048 by slicing the K/V of a 16K checkpoint. An edit
near the start can invalidate every saved cut. An earlier checkpoint is usable
only if it was saved, the full prefix matches and its adapter can resume there.

## Placement and recovery policy

1. Try the engine's resident path. Preserve its normal chunk boundaries.
2. Consider valid saved cuts in the same domain. Price each as restore cost plus
   the cost of the uncached suffix. Include cold prefill as a candidate.
3. Verify the chosen bytes before consumption. On rejection reset affected
   engine state and prefill normally. Report the actual restored length.
4. At a safe boundary, consider the likely number of returns and the savings over
   the *next best* path. Charge the write and memory it displaces. Save only
   when the incremental benefit justifies it.
5. Distinguish RAM acceptance from a durable commit. Check the persistence
   result before promising that a checkpoint will survive a restart.

On the [llama.cpp CPU path](llama-cpp/README.md#price-restores-and-save-intermediate-cuts),
a caller can choose safe intermediate cuts and supply prices for the
[tier planner](docs/tiering.md#choose-a-complete-prefix). On the
[llm.asm prefix path](llm-asm/README.md#compare-tiers-in-one-prefix-binary),
the engine checks resident state first and can fall back to host checkpoints.
The default host lookup uses the longest compatible match. On the paged
prefix build, [explicit prices](llm-asm/regions.md#price-host-restore-and-admission)
can select a shorter cut or recompute and skip capture before device readback.
Prices are estimates. Host storage does not extend the
engine's context window or remove the allocation needed for active inference.

## Choosing an integration

| Situation | Start with |
|---|---|
| One resident prompt and its recent extensions | Engine-native prefix reuse |
| Many unrelated contexts or a hybrid model with a custom state layout | context.asm and an engine adapter |
| Mid-generation sampling, snapshots and branches | [llama.cpp named sessions](docs/sessions.md) on the documented profile |
| Prefix pages managed by vLLM or SGLang | [KV connectors](connectors/README.md), without sampler recovery |
| Structured ordinary KV with a Rust storage contract | Compare [kvpack production v1](https://github.com/High-Performance-AI-Lab/kvpack/blob/a0452082617e4bdecf5f94c9f53aa43611fb59e0/docs/SUPPORT_MATRIX.md) |
| Shared cluster pools or bulk transport | Evaluate Mooncake, UMBP or NIXL for the matching layer |

## What the first workload established

On [Stories15M CPU](benchmarks/switch/REPORT.md), one extra checkpoint
helped a middle edit and did nothing for an early edit. Median generation
time for ten requests was 1,137 ms with caching off, 684 ms with only the
last cut and 678 ms with the extra cut. The extra cut increased p95 TTFT.
[Grouping the writes](benchmarks/switch/REPORT.md#publishing-multiple-cuts-together)
reduced time spent saving; total generation time improved in just 10 of 18 pairs.
These results support making placement configurable. They do not measure GPU
savings. See the [roadmap](TODO.md) for outstanding hardware checks.

In the [six-mode RTX 4090 trace](benchmarks/qwen4/SWITCH.md), resident reuse
already served an immediate repeat in 0.80 ms. Keeping two host checkpoints
behind it reduced the return after B from 147.87 to 51.38 ms. The ten TTFTs
summed to 1.226 s instead of 1.348 s, but the first request was slower and
the two-worker wall times were close. Prefer the resident path when returns
after displacement are rare.

For engines that store ordinary KV, compare the [same byte workload](benchmarks/ordinary-kv/README.md)
before choosing a backend. Avoiding whole-state buffers reduced [RAM copy
time](benchmarks/ordinary-kv/COPY.md) and [restart time](benchmarks/ordinary-kv/REOPEN.md)
in a Linux guest. Those figures exclude model execution. They cannot predict
the time to the first token or establish equivalent durability.

The [v1 release checklist](V1.md) separates the local compatibility contract from
the evidence needed to extend this result to other workloads.

## What would prove the thesis?

Compare cold, native-only, RAM, file and combined paths under the same GPU budget.
Use repeated prompts, suffixes, sibling requests, unrelated switches, changed source
files, eviction and a fresh worker. Count every request including cold misses.
Verify matching token IDs under the same execution profile and check the reported
hit against the state actually consumed. Keep model load, save time, lookup,
validation, device copy and residual prefill separate.

Report end-to-end workload time, p50/p95 time to first token, avoided GPU work,
peak VRAM and host memory, bytes written and wrong restores. A fast restore with
a slower overall workload is a loss. Keep OS cache hits separate from physical
SSD reads. The [existing measurements](benchmarks/README.md) cover specific
adapters and hardware; they do not establish a general speed advantage.
