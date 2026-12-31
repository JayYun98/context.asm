# context.asm documentation

A checkpoint captures one point in an inference run. The engine decides what it needs to continue. The store matches token IDs, moves bytes between tiers and checks the record before returning it. A valid record still needs a compatible engine to read it.

## How it works

Follow one checkpoint from a token match to a process restart, or jump straight to the question you have. Each article walks through a concrete example and links to the implementation.

1. **Checkpoint engine** — [Why four matching tokens can be a hit and three a miss](inside/checkpoints.md)
2. **Hierarchical memory** — [How a single checkpoint can live in VRAM, RAM and a file](inside/tiers.md)
3. **Paged storage** — [Why changing two bytes can write two pages](inside/pages.md)
4. **Async I/O and transport** — [What happens while the next prompt loads](inside/transport.md)
5. **Session management** — [Why the last token has to wait](inside/sessions.md)
6. **Engine integrations** — [Two engines, two ways to resume a prompt](inside/engines.md)
7. **Observability and developer tools** — [How to tell whether a cache hit saved work](inside/observability.md)
8. **Experimental modules** — [When the weights are larger than VRAM](inside/experiments.md)

## Choose a starting point

| Goal | Start here | What to check |
|---|---|---|
| Try the library without weights | [Native prefix demo](../examples/README.md#try-the-cache-without-a-model) | A new cache finds four tokens on disk. |
| Continue generation in another process | [Stories15M walkthrough](../examples/README.md) | The split and uninterrupted runs have identical ID arrays. |
| Save, branch or move a running session | [CLI and Python SDK](sessions.md) | A snapshot stays fixed when its branch advances. |
| Avoid evaluating a repeated prompt | [llama.cpp prompt driver](../llama-cpp/README.md#keep-a-and-b-in-memory) | The response reports the source and reused positions. |
| Preserve an idle server slot | [llama-server restart](sessions.md#save-a-llama-server-slot) | The server reuses the evaluated positions. |
| Inspect or repack a store | [Offline tools](paged.md#inspect-and-migrate) | The source is closed and both stores export the same records. |
| Check a performance claim | [Benchmark index](../benchmarks/README.md) | Compare the same engine, hardware and timing window. |

For cross-host routing see the [replicated index](distributed.md) and [RDMA transfer](../rdma/README.md). For engine-managed KV pages see the [vLLM and SGLang plugins](../connectors/README.md). For sampled GPU decoding see the [restart test](../llama-cpp/README.md#verify-gpu-resume).

## Embed the library

The [NASM core](../src/context.asm) stores whole records. The [page store](../paged/) adds shared pages, asynchronous reads and optional device mirrors. Both expose [ABI 1](cache.md#abi-1). Link one library per consumer.

| Build from the root | Interface | Use it for |
|---|---|---|
| `make` | [context.h](../context.h) | Whole checkpoints in RAM, local files or connected sockets |
| `make paged` | [paged.h](../paged.h) | Shared pages, forks, tier limits and prefetch |
| `make install-tools PREFIX="$HOME/.local"` | [ctx](../tools/ctx) | Install the page library and CLI. Build [the worker](../llama-cpp/README.md#build) separately for generation. |
| `make paged` | [Python or Rust](paged.md#create-a-branch) | Read and fork the same native store across languages |

1. Create a cache with `cc_create`, or link `build/libcontext-paged.a` and call `cc_create_paged`. Use a distinct 32-byte domain for each model, tokenizer, state format, and engine configuration.
2. For persistence, bind a private directory with `cc_bind`. Otherwise the cache uses RAM.
3. Call `cc_borrow` to read a validated view or `cc_match` to copy the state. Check the engine payload and resume at `hit.tokens`. On a miss, process the full prompt.
4. At a reusable boundary, call `cc_capture` to serialize into scratch or `cc_put` to store existing bytes. For file writes, check `cc_status` after admission.

For GPU mirrors, [queue page transfers](tiering.md) with `cc_transfer_submit`. Reap each ticket before resizing the CUDA allocation. Set live RAM, device and file budgets with `cc_tier_limits`. An engine can compare restore and recompute costs before prefetching a checkpoint.

See the [C example and cache reference](cache.md) for memory limits, file reads, and peer transfers.

Use the [adapter checks](certification.md) to exercise a new integration. The [record format](cache.md#record-format-1) describes exported bytes. The [page catalog](paged.md#storage-format-and-recovery) describes the local working directory.

## Compatibility

- **Platform.** The native libraries target Linux x86-64. A [packaged worker in Docker](../llama-cpp/README.md#reuse-a-build-with-docker) runs on a Mac. The [Metal transfer test](../tests/metal/README.md) and [UEFI module](../experimental/uefi/README.md) have separate scopes.
- **State.** The library treats the payload as opaque bytes. A transformer may need attention keys and values. A hybrid model may need recurrent state and convolution history too. The [llama.cpp worker](../llama-cpp/session.cpp) also saves sampling state. Other adapters must define their own boundary.
- **Recovery.** A controlled pause saves the last emitted ID. After a hard kill, recover the last published checkpoint. A streaming client must discard any later output before it appends new tokens. [Storage limits and trust model](sessions.md#storage-and-recovery)
- **Memory.** The engine owns its live tensors. Saving a checkpoint gives you a point you can restore later. It does not extend a model's context window. The [tier policy](tiering.md) manages committed pages. The [Qwen4](../experimental/qwen4/README.md) and [DeepSeek](../experimental/deepseek/README.md) runners place model weights separately.

## Where context.asm fits

If you control the inference loop and want to stop a worker between requests, start with a local checkpoint. The core uses a bounded scan of saved keys. The caller opens peer connections. The optional [directory](distributed.md) maps prefixes to configured owners. You supply scheduling and transport security.

| Project | When to use it |
|---|---|
| **context.asm** | Embed checkpoint reuse in a Linux x86-64 engine. Keep the checkpoint and sampler history local with the llama.cpp adapter. |
| [LMCache](https://github.com/LMCache/LMCache) | Integrate tiered KV reuse across CPU memory, local storage and remote backends in a serving stack. |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Share a distributed KV store and use the Transfer Engine to move data between serving instances. |
| [ROCm/MoRI](https://github.com/ROCm/mori) | Use MoRI-IO for transport and [UMBP](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-master-control-plane.md) for managed memory pools and SSD staging on the AMD stack. |

These projects use different interfaces. The [peer protocol](cache.md#peer-transfers) has no wire compatibility with them. We have no direct performance comparison with these systems.

## Source notices

Original context.asm code is licensed under the [Apache License 2.0](../LICENSE) (`Apache-2.0`). Native installs include the text at `$PREFIX/share/licenses/context-asm/LICENSE`. Third-party code retains its own terms.

The repository includes separate upstream notices for [llm.asm](../llm-asm/LICENSE.upstream) and [Strata](../experimental/qwen4/LICENSE.upstream). The [llama.cpp package](../llama-cpp/Makefile) ships the project license as `LICENSE` and the engine license as `LICENSE.llama` in the runtime. The [DeepSeek build](../experimental/deepseek/README.md#build-and-run) retains the Project Maya license. The repository does not include model weights.

[Project overview](../README.md) · [Tests and contributions](../CONTRIBUTING.md)
