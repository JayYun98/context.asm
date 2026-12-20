<div align="center">

# context.asm

**A daemonless, zero-dependency checkpoint library for LLM inference.**

[Quick start](#quick-start) · [Compare](#how-it-compares) · [C API](context.h) · [Adapters](#6-engine-integrations) · [Benchmarks](#benchmarks) · [Docs](docs/README.md)

</div>

Think of SQLite’s deployment model, applied to inference state. Link `libcontext` into your engine, open a local directory and save **token IDs plus the bytes your engine needs to resume**. A new process can pick up at the longest saved prefix.

```text
    llm.asm               llama.cpp             Your engine
  Qwen4 adapter         State adapter          Custom adapter
        │                     │                      │
        └─────────────────────┼──────────────────────┘
                         context.h
                         C ABI v1
                              │
                         context.asm
                              ├── Prefix matching
                              ├── DRAM cache
                              ├── SSD persistence
                              ├── Async prefetch
                              └── Peer transfer
```

**One core, many engines.** The adapter understands KV tensors, recurrent state and convolution history. The core sees bytes. Engines share the storage API; restoring a payload requires a compatible adapter.

| What you can do | How it works |
|---|---|
| [**Persist**](docs/cache.md#file-storage) | Save a checkpoint to a local file. Reopen it after the worker exits. |
| [**Reuse**](docs/cache.md#lookups-and-writes) | Restore an exact prompt or a saved prefix and evaluate only the remaining tokens. |
| [**Tier**](docs/tiering.md) | Set VRAM, RAM and file budgets. Assemble one checkpoint from pages across all three. |
| [**Fork**](docs/paged.md#create-a-branch) | Start a branch from a checkpoint. Share unchanged pages and write new pages as the branch changes. |
| [**Transfer**](docs/sessions.md#move-a-session) | Fetch a checkpoint over a socket or move a paused session to another worker. |

The native core runs inside your process on **Linux x86-64**. It calls Linux directly and links without libc or any other shared library. The CLI, model adapters and optional CUDA backend have their own dependencies.

## How it compares

Where should inference state live, and who manages it?

| Project | What the engine hands off | Where it runs | Storage and transport |
|---|---|---|---|
| **context.asm** | Token IDs and an opaque checkpoint, including hybrid model state | Link the [C library](docs/README.md#embed-the-library) into your process | Local RAM and files, optional device pages, caller-connected sockets |
| [LMCache](https://github.com/LMCache/LMCache) | KV cache through a serving engine connector | [Multiprocess service](https://docs.lmcache.ai/getting_started/quickstart.html) shared by engine instances | CPU memory, local storage and remote backends |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | KV blocks and other objects shared across workers | Mooncake Store pools resources across nodes | [Transfer Engine](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/) moves data over transports including TCP and RDMA |
| [AMD MoRI](https://github.com/ROCm/mori) | Keyed blocks for UMBP and buffers for MoRI-IO | [UMBP pools](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-master-control-plane.md) with peer services and a master in distributed mode | UMBP manages memory and SSD tiers. MoRI-IO handles point-to-point transfers, including RDMA. |

Choose **context.asm** if you own the inference loop and want to add persistence without deploying a cache service. The library has no cluster directory, built-in RDMA transport or drop-in vLLM or SGLang connector.

## Quick start

On Linux x86-64, install GNU Make, NASM and GNU binutils. The demo also needs Python 3.9+. It uses a temporary directory and a small stand-in for model state.

```sh
git clone https://github.com/JayYun98/context.asm.git
cd context.asm
make
make -s demo
```

![The first lookup misses. A different suffix reuses four tokens in RAM. A fresh cache restores them from disk. Changing the prefix causes a miss.](docs/assets/prefix-demo.svg)

The [demo](examples/prefix.py) saves state after `11 22 33 44`. Changing token five still gives a four-token hit. Changing token four gives a miss: the engine never saved a checkpoint at token three.

[Link the C library](#1-checkpoint-engine) · [Try a real model](#try-it-with-llamacpp) · [Use Python or Rust](docs/paged.md#create-a-branch) · [Run on a Mac with Docker](llama-cpp/README.md#reuse-a-build-with-docker)

## 1. Checkpoint engine

Build with `make` and link `build/libcontext.a` or `build/libcontext.so.1`. Give each model, tokenizer, engine build and state format a distinct 32-byte domain. Use one owner per cache.

The adapter decides when to capture state. The core finds the longest complete saved prefix or an exact match, validates the record and evicts the least recently used RAM entry when the cache fills.

<details>
<summary>Try a complete C example: store four tokens, then match a five-token prompt</summary>

```c
#include "context.h"
#include <stdio.h>

int main(void) {
    const uint8_t domain[32] = {1};  /* Demo only. */
    const uint32_t prefix[] = {11, 22, 33, 44};
    const uint32_t prompt[] = {11, 22, 33, 44, 66};
    const char state[] = "engine state at position 4";
    char out[sizeof state];

    cc_cache *cache = cc_create(2, 4096, domain);
    if (!cache) return 1;
    if (!cc_put(cache, prefix, 4, state, sizeof state)) {
        cc_destroy(cache);
        return 1;
    }
    cc_result hit = cc_match(cache, prompt, 5, out, sizeof out);
    cc_destroy(cache);
    if (hit.tokens != 4 || hit.bytes != sizeof state) return 1;
    puts(out);
    return 0;
}
```

Save as `build/example.c`, then run:

```sh
cc -I. build/example.c build/libcontext.a -o build/example
build/example
```

Expect `engine state at position 4`.

</details>

In your adapter, validate the returned payload before resuming at `hit.tokens`. If the model requires the original prefill shape, use `cc_borrow_exact` to reject shorter prefixes.

- **Read and write:** `cc_capture` lets the engine serialize into scratch space. `cc_borrow` returns a temporary view without an extra copy to the caller.
- **Persist:** call `cc_bind` with a private directory before writing. Check `cc_status` after admission. A RAM hit alone says nothing about durability.
- **Exchange:** `cc_export` and `cc_import` use the versioned [CTXASM01 record](docs/cache.md#record-format-1). [C ABI v1](docs/cache.md#abi-1) and the file format have independent versions.

The [x86-64 NASM core](src/context.asm) measured **4,167 bytes of machine code** in `.text` with NASM 2.16.01 and GNU ld 2.42. The complete shared library was 23,640 bytes. These sizes exclude stored data, optional modules and the inference engine.

## 2. Hierarchical memory

Run `make paged` to build the [page store](docs/paged.md) with a C11 compiler and Linux headers. Link `libcontext-paged` instead of `libcontext`. It includes the core and adds the [paged C ABI](paged.h).

| Tier | Role |
|---|---|
| VRAM | An optional device mirror holds frequently requested pages. |
| Host DRAM | The store retains recently used pages and assembles complete checkpoints. |
| SSD or other local storage | A bound directory holds committed pages and the index needed to reopen the store. |

A single lookup can combine pages from all three tiers. If a device copy fails validation, the store can fall back to RAM or disk. A checkpoint captures a point in time. Your engine must publish new state when its live tensors change.

Use [live budgets](docs/tiering.md#change-live-budgets) to cap each tier. Set per-page and per-token costs to let `cc_tier_plan` compare a restore with recomputing the prompt. The CUDA adapter can resize its allocation at request boundaries to leave room for inference.

## 3. Paged storage

Fork a saved checkpoint with `cc_fork`. The branch starts with references to the original pages. An edit replaces the affected pages, and evicting the parent leaves the branch intact.

- **Page sharing.** Choose a power-of-two page size from 4 KiB to 1 MiB. A hash finds candidates. The store checks length and byte equality before sharing.
- **Incremental saves.** Named sessions also find matching 16 KiB pages that shifted when a sequence grew. The engine still serializes its full state.
- **Recovery.** The writer syncs new pages before publishing the replacement catalog. On restart the reader validates the catalog and checks pages as it loads them.

In the [4,096-token Stories15M run](benchmarks/p29-p37/REPORT.md#what-changed-on-disk), the final save wrote **22.24%** of the logical checkpoint as new page data. Short Mamba runs wrote **100%**. Sharing depends on the engine's layout.

[Branch in Python or Rust](docs/paged.md#create-a-branch) · [Storage format](docs/paged.md#storage-format-and-recovery) · [Repack a store](docs/paged.md#inspect-and-migrate)

## 4. Async I/O and transport

- **File prefetch.** Start a read with `cc_submit` while another request decodes. Poll or wait with `cc_complete`. The paged backend can use `io_uring` or a local worker.
- **GPU transfers.** [Queue CUDA uploads and downloads](docs/tiering.md#queue-page-transfers) through pinned host buffers. Each ticket supports polling, waiting and cancellation. The [RTX 4090 check](benchmarks/p29-p37/REPORT.md#rtx-4090) exercised three concurrent transfers in each direction.
- **Peer transfer.** Call `cc_serve` and `cc_fetch` on a connected stream to exchange a complete record. The caller supplies the connection, authentication and timeouts. [Wire format](docs/cache.md#peer-transfers)
- **Session handoff.** The CLI pauses the sender at a token boundary. The receiver requests missing pages, verifies the complete checkpoint and publishes it. With `--move`, the sender drops its copy only after acknowledgment. [Local and SSH commands](docs/sessions.md#move-a-session)

The handoff test used two local processes. It did not exercise SSH between physical hosts.

## 5. Session management

A **session** names a checkpoint that can advance. A **snapshot** pins one saved state. A **branch** gives that state a new writable name.

### Try it with llama.cpp

[Build the CPU adapter and download Stories15M](llama-cpp/README.md#build). Run these commands from the repository root. The first worker exits after 53 tokens. A new worker loads the session and generates 75 more.

```sh
CTX_SESSIONS=$(mktemp -d "$PWD/build/story.XXXXXX")
export CTX_SESSIONS
tools/ctx run build/stories.gguf --session story --prompt 'Once upon a time,' \
  --seed 321 --temperature 0.95 --repeat 1.08 --tokens 53 > "$CTX_SESSIONS/first.json"
tools/ctx snapshot story before
tools/ctx resume story --model build/stories.gguf --tokens 75 > "$CTX_SESSIONS/next.json"
tools/ctx sessions --once
```

```text
context.asm   Sessions    2

   Name                                   State      Tokens    MiB    Head
>  before                                 snapshot       53    0.4    ab25b2a1
   story                                  paused        128    0.9    fa0fd513
```

Open `$CTX_SESSIONS/next.json`. The response contains `"from": 53` and 75 new IDs. [Compare all 128 IDs yourself](examples/README.md#compare-the-token-ids), [branch from the snapshot](examples/README.md#branch-without-changing-the-original) or [troubleshoot a failed run](examples/README.md#troubleshooting).

The [session worker](llama-cpp/session.cpp) restores sequence state, the pending token and the random generator. It reconstructs grammar and repetition history from the saved IDs. Keep the model and runtime fixed.

| Task | Commands |
|---|---|
| Pause at the next token | Ctrl+C or `ctx suspend` |
| Recover after a hard kill | Add `--every 64` to publish recovery points. Resume from the last completed save. |
| Explore a saved state | `ctx snapshot`, `ctx branch`, `ctx checkout`, `ctx diff`, `ctx rollback` |
| Manage names and move work | `ctx list`, `ctx delete`, `ctx handoff` |

[Session CLI and Python SDK](docs/sessions.md) · [Storage limits and recovery](docs/sessions.md#storage-and-recovery)

## 6. Engine integrations

| Integration | What the adapter saves | How to use it |
|---|---|---|
| [llm.asm](llm-asm/README.md) | Qwen4 attention K/V, recurrent state, convolution buffers, PLE history and position | Restore a complete prompt chunk before the final suffix. |
| [llama.cpp](llama-cpp/README.md) | Sequence state and logits for an exact prompt, or state at an aligned prefix | Reuse prefill, or use the session worker to continue sampled output. |
| [llama-server](docs/sessions.md#save-a-llama-server-slot) | One idle server slot | Restart with the evaluated prefix. The next request supplies its own sampler. |
| [Your engine](docs/certification.md) | Your own payload behind the same token and domain key | Choose a safe boundary. Check a real restore against a cold run, token by token. |

The [Python](bindings/python/context_asm/) and [Rust](bindings/rust/) clients use the same native page store. Both expose lookup, branching, import, export and peer operations. Python also drives [named sessions](docs/sessions.md#use-the-python-sdk).

## 7. Observability and developer tools

Run `tools/ctx` from the checkout or [install the CLI](docs/paged.md#build-and-install). Try the monitor on a recorded request without loading a model:

```sh
tools/ctx top benchmarks/p21-p28/demo.stats.json --once
```

| Command | What it shows or changes |
|---|---|
| `ctx top` | Tier usage, hits, evictions, transferred bytes, reused tokens and timing from the driver |
| `ctx sessions` | Live sessions. Press **p** to pause, **s** to snapshot or **b** to branch. |
| `ctx inspect` / `ctx verify` | Inspect the catalog or validate complete records with the writer closed. |
| `ctx estimate` / `ctx migrate` | Compare page sizes or copy a store into a new layout and verify the result. |
| `ctx certify` / `ctx check` | Run the adapter parity checks or verify a saved report offline. |

Use [`cc_metrics_read`](paged.h) for counters in your own engine, including mixed hits, distinct pages, upload and download volumes, I/O fallbacks and rejected reads.

## 8. Experimental modules

These are separate runners and test targets. Linking the checkpoint library does not change how your engine places weights.

| Module | What has been demonstrated |
|---|---|
| [Qwen4 expert placement](q4/README.md) | Run 26.15 GiB of main weights on a 23.99 GiB RTX 4090 using pinned host RAM. Promote hot experts and lend GPU memory to the growing KV cache. [Strata comparison](benchmarks/README.md#qwen4-on-an-rtx-4090) |
| [DeepSeek GGUF ranges](ds41/README.md) | Fetch verified expert weights and Engram rows on demand and reuse them offline. The [4090 replay](benchmarks/README.md#deepseek-on-an-rtx-4090) covered one fixed input. |
| [Apple Metal](tests/metal/README.md) | Check page transfers through a private Metal buffer. Inference ran on the CPU. |
| [UEFI storage](uefi/README.md) | Save a synthetic checkpoint with EFI Block I/O and recover it after a cold boot in QEMU. |

## Benchmarks

### llm.asm: restore a hybrid model after restart

On a single RTX 4090, a fresh llm.asm process restored **15,872 of 16,075 prompt tokens** from disk. Qwen4-35B-A3B evaluated the remaining 203 tokens and produced the same 100 greedy IDs as the cache-off run.

[![Qwen4 on an RTX 4090. With the cache off, prefill covers 16,075 tokens. After restart, the engine restores 31 blocks of 512 tokens and evaluates 203. All 100 output IDs match.](docs/assets/qwen4-restart.png)](benchmarks/4090-p8/results/native-final.jsonl)

The [Qwen4 adapter](llm-asm/context_q4.inc) used IQ4_XS weights, FP16 KV, 512-token chunks and no MTP. We also read 391,217,152 bytes back from the GPU to check the restored state. The chart counts tokens, not time saved. [Raw IDs](benchmarks/4090-p8/results/native-final.jsonl) · [Test harness](benchmarks/4090-p8/native_gate.py) · [Full report](benchmarks/4090-p8/REPORT.md)

### llama.cpp: return to a prompt

On Qwen3.5 0.8B, a RAM hit reduced time to the first token from **6,452 ms to 3.55 ms**. Generating all 64 tokens took 6.68 s instead of 12.97 s. Reusing the prompt skipped prefill. Decode stayed near 10 tokens/s.

The table shows medians from six A → B → A rotations on an Apple M5 Pro running Linux x86-64 in Docker, one CPU thread. Off, RAM, File and Restart measure milliseconds to the first token **after model load**. Restart uses a fresh process. The OS may cache file reads.

| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |
|---|---:|---:|---:|---:|---:|---:|
| Stories15M Q8_0 | 142/142 | 117.08 | 1.74 | 2.33 | 3.69 | 332.74 / 333.45 |
| Mamba 130M F16 | 135/135 | 1,255.15 | 1.52 | 2.29 | 3.99 | 67.32 / 68.63 |
| Qwen3.5 0.8B Q4_K_M | 135/135 | 6,452.28 | 3.55 | 8.61 | 17.06 | 9.80 / 9.44 |
| Qwen3.5 0.8B Q4_K_M, chunk32 | 128/135 | 6,492.11 | 471.90 | 482.39 | 499.95 | 9.83 / 9.75 |

All 38,400 IDs in this comparison matched their controls. A separate [pressure test](benchmarks/p21-p28/REPORT.md#checkpoint-churn-and-restarts) matched **1,777,664 generated IDs** across 77 restarts and 10,586 evictions. [Why exact prompts are the default](benchmarks/p21-p28/REPORT.md#why-exact-prompt-matching-is-the-default)

### llama.cpp: resume during generation

Across 30 short trials and a 4,096-token run, **7,936 of 7,936 IDs matched** uninterrupted controls. That includes all **3,129 IDs generated after restart**. The CPU tests cover Stories15M, Mamba 130M and Qwen3.5 0.8B with greedy and seeded sampling.

Restoring the seeded Qwen state took 6.22 ms at the median. Starting a worker, loading the model and producing the next token took 2.17 s. For short jobs, restarting can cost more than keeping the worker alive. [Per-model timings and raw IDs](benchmarks/p29-p37/REPORT.md#local-generation)

### Verify the recorded runs

Run from the repository root with Make and Python 3.9+. These commands check the saved traces without loading a model or using a GPU.

```sh
make -s test-report
python3 benchmarks/4090-p8/summarize.py
```

[Documentation](docs/README.md) · [Benchmark index](benchmarks/README.md) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/JayYun98/context.asm/issues) · [Source notices](docs/README.md#source-notices)
