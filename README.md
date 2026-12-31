<div align="center">

# context.asm

**Keep inference state beyond GPU memory.**

Your engine defines the state. context.asm manages where it lives.

[Product design](PRODUCT.md) · [v1 checklist](V1.md) · [Roadmap](TODO.md) · Linux x86-64 · [C ABI v1](context.h) · [Quick start](docs/inside/checkpoints.md#try-it-without-a-model) · [Examples](examples/README.md) · [Documentation](docs/README.md) · [Benchmarks](benchmarks/README.md)

</div>

```text
   llm.asm             llama.cpp           Your engine
 Qwen4 adapter       State adapter       Custom adapter
       └───────────────────┼───────────────────┘
                       context.h
                           │
                      context.asm
          Token prefixes + opaque state bytes
```

The native core stores engine-defined checkpoints without a daemon or external runtime dependencies.

| Feature | Description |
|---|---|
| **Persist** | Save inference state across process restarts. |
| **Reuse** | Skip prefill for a saved prompt or prefix. |
| **Tier** | Spread checkpoint pages across VRAM, RAM and SSD. |
| **Fork** | Branch a session without copying every page. |
| **Transfer** | Move a checkpoint to another worker. |

## How it compares

| Project | Integration | Storage and transport |
|---|---|---|
| **context.asm** | Embedded library for engine-defined checkpoints | RAM, local files, optional GPU pages, TCP or RDMA |
| [kvpack](https://github.com/High-Performance-AI-Lab/kvpack) | Rust API for structured state planes | Local packs and handoff |
| [LMCache](https://github.com/LMCache/LMCache) | [KV cache reuse](https://docs.lmcache.ai/getting_started/quickstart.html) for inference engines | CPU memory, local storage and remote backends |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Distributed object and KV store | Shared pools and a [Transfer Engine](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/) with TCP and RDMA |
| [AMD MoRI](https://github.com/ROCm/mori) | [UMBP](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-master-control-plane.md) for keyed blocks, MoRI-IO for transport | Memory and SSD tiers, point-to-point transfers over RDMA |

## 1. [Checkpoint engine](docs/inside/checkpoints.md)

| Feature | Description |
|---|---|
| Engine independence | Store token IDs and opaque bytes from any compatible adapter. |
| Prefix matching | Find the longest complete saved prefix. |
| Exact matching | Require the entire token sequence to match. |
| Hybrid state | Keep KV, recurrent state and convolution history together. |
| Borrowed reads | Read a temporary view without copying into a caller buffer. |
| Direct capture | Let the engine serialize into library scratch space. |
| Domain isolation | Separate incompatible models, tokenizers and builds. |
| LRU eviction | Replace the least recently used RAM entry. |
| Portable records | Import and export versioned CTXASM01 records. |
| Integrity checks | Reject malformed or damaged records. |

## 2. [Hierarchical memory](docs/inside/tiers.md)

| Feature | Description |
|---|---|
| GPU mirror | Keep hot pages in an optional device buffer. |
| DRAM cache | Retain recent pages in host memory. |
| SSD persistence | Reopen committed checkpoints from local storage. |
| Mixed-tier restore | Combine pages from several tiers in one lookup. |
| Promotion and demotion | Move pages as demand and available memory change. |
| Live budgets | Adjust device, RAM and file limits at runtime. |
| VRAM reserve | Resize the CUDA mirror to leave room for inference. |
| Cost-aware placement | Prefer a cheaper copy when several are available. |
| Restore vs. recompute | Compare estimated read cost with prefill cost. |
| Device fallback | Retry from RAM or disk if a device copy fails. |

## 3. [Paged storage](docs/inside/pages.md)

| Feature | Description |
|---|---|
| Configurable page size | Choose a power of two from 4 KiB to 1 MiB. |
| Deduplication | Store identical page contents once. |
| Copy-on-Write | Replace only pages touched by an edit. |
| Shared checkpoints | Let branches reference the same unchanged pages. |
| Incremental persistence | Write only new page data on subsequent saves. |
| Shift-aware matching | Reuse full pages that moved within a session. |
| Reference tracking | Keep shared pages alive after parent eviction. |
| Atomic commit | Publish a new catalog in one rename. |
| Crash recovery | Reopen the last intact committed state. |
| Storage migration | Convert between whole records and paged storage. |
| Capacity estimation | Estimate space savings at different page sizes. |

## 4. [Async I/O and transport](docs/inside/transport.md)

| Feature | Description |
|---|---|
| Prefetch | Load the next checkpoint while the engine decodes. |
| Async file reads | Use Linux `io_uring` or a local worker. |
| CUDA DMA | Queue GPU transfers through pinned host memory. |
| Concurrent transfers | Track, poll, wait for or cancel individual tickets. |
| Peer transfer | Fetch complete records over connected sockets. |
| [Distributed prefix index](docs/distributed.md) | Find the longest live prefix across replicas and retry stale peers. |
| [RDMA transfer](rdma/README.md) | Exchange checkpoint records over rdma-core rsockets. |
| Delta transfer | Send only missing session pages. |
| Local or SSH handoff | Pause a session and copy it to another store. |
| Durable acknowledgment | Confirm the new copy before removing the original. |

## 5. [Session management](docs/inside/sessions.md)

| Feature | Description |
|---|---|
| Named sessions | Start, list, select and delete saved generations. |
| Pause and resume | Continue sampling in a new llama.cpp CPU worker. |
| Sampler recovery | Restore RNG state and rebuild grammar and repetition history. |
| Autosave | Publish a recovery point every N tokens. |
| Snapshots | Pin a read-only generation. |
| Branching | Continue from a snapshot under a new name. |
| Diff and rollback | Compare changed pages or restore an earlier head. |

## 6. [Engine integrations](docs/inside/engines.md)

| Feature | Description |
|---|---|
| C ABI v1 | Link the core from C or C++ on Linux x86-64. |
| Python SDK | Manage checkpoints, sessions and generation. |
| [Rust bindings](bindings/rust/README.md) | Batch writes, append hybrid state, price prefixes and fork checkpoints. |
| llm.asm | Save Qwen4 hybrid state at prompt chunk boundaries. |
| llama.cpp | Reuse prompts or resume a sampled generation. |
| [GPU resume check](llama-cpp/README.md#verify-gpu-resume) | Compare every generated ID and the host sampler state after restart. |
| [vLLM V1](connectors/README.md#vllm-0110) | Save and reload complete prompt blocks on a single eager worker. |
| [SGLang HiCache](connectors/README.md#sglang-056) | Persist host KV pages through a dynamic storage backend. |
| llama-server | Save and restore an idle server slot. |
| Custom adapters | Define your own payload and safe restore boundary. |

## 7. [Observability and developer tools](docs/inside/observability.md)

| Feature | Description |
|---|---|
| Live cache monitor | Track tier usage, hits and latency with `ctx top`. |
| Session TUI | Pause, snapshot and branch with `ctx sessions`. |
| Metrics API | Read reuse, eviction, transfer and error counters. |
| Inspection | List keys and capacity with `ctx inspect`. |
| Verification | Check record integrity with `ctx verify`. |
| Repacking | Compare and convert layouts with `ctx estimate` and `ctx migrate`. |
| Adapter checks | Compare generated IDs with `ctx certify` and replay results with `ctx check`. |

## 8. [Experimental modules](docs/inside/experiments.md)

| Feature | Description |
|---|---|
| MoE expert offloading | Keep Qwen4 experts in host RAM and hot copies in VRAM. |
| Hot expert tracking | Update GPU placement from routing counts. |
| Elastic VRAM | Lend expert memory to the growing KV cache. |
| GGUF range loading | Fetch verified DeepSeek weight ranges on demand. |
| Expert prefetch | Stage related expert matrices ahead of use. |
| Offline weight cache | Reuse verified local ranges without a network. |
| Apple Metal test | Check page transfers through a private GPU buffer. |
| UEFI storage | Recover a checkpoint after a QEMU cold boot. |

## License

Original context.asm code is licensed under the [Apache License 2.0](LICENSE).
Third-party components retain their [upstream licenses](docs/README.md#source-notices).

[How it works](docs/README.md#how-it-works) · [API reference](docs/cache.md) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/JayYun98/context.asm/issues) · [Source notices](docs/README.md#source-notices)
