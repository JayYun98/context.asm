<div align="center">

# context.asm

**An embeddable checkpoint engine for LLM inference, written in x86-64 assembly.**

[**4,167 bytes** of core machine code](#inside-the-core) · NASM · Linux x86-64 · C ABI · No libc · No cache daemon

[RTX 4090](#qwen4-on-one-rtx-4090) · [Architecture](#inside-the-core) · [Quick start](#quick-start) · [Benchmarks](#benchmarks) · [Documentation](docs/README.md)

</div>

## Qwen4 on one RTX 4090

**Restart a 16,075-token prompt with only 203 tokens left to prefill.**

We ran Qwen4-35B-A3B in [llm.asm](llm-asm/README.md), saved its inference state to disk and shut down the worker. On restart, the engine restored **15,872 tokens** and generated the same **100 token IDs** as the run with caching disabled.

[![Qwen4 on an RTX 4090. With the cache off, prefill covers 16,075 tokens. After restart, the engine restores 31 blocks of 512 tokens and evaluates 203. All 100 output IDs match.](docs/assets/qwen4-restart.png)](benchmarks/4090-p8/results/native-final.jsonl)

Qwen4 mixes attention with recurrent layers, so a KV cache alone cannot reconstruct the next step. The [adapter](llm-asm/context_q4.inc) saves attention keys and values, convolution buffers, recurrent state, PLE history and position together. The [NASM core](src/context.asm) indexes those bytes by token prefix without knowing the model’s tensor layout.

### What came back from disk

| Prompt tokens | Restored | Left to prefill | Bytes verified by GPU readback | Generated IDs matched |
|---:|---:|---:|---:|---:|
| 1,115 | 1,024 | 91 | 87,130,112 | 100/100 |
| 4,075 | 3,584 | 491 | 139,558,912 | 100/100 |
| 16,075 | 15,872 | 203 | 391,217,152 | 100/100 |

The [Linux overlay](llm-asm/README.md#optional-disk-build) used Qwen4 IQ4_XS, FP16 KV, 512-token prefill chunks and greedy decoding with MTP off. The longest prompt had 31 complete chunks and a 203-token tail. Restoring the 31 chunks skipped **98.7% of the prompt tokens**. The engine evaluated the tail to produce fresh logits.

On all 10 hits across RAM, disk and prefetch, we overwrote the host staging buffer and read the state back from the GPU for a byte comparison. A separate [overlap test](benchmarks/4090-p8/results/overlap.json) showed the worker generating one response while the next prompt's checkpoint was loading.

[Raw IDs](benchmarks/4090-p8/results/native-final.jsonl) · [Test harness](benchmarks/4090-p8/native_gate.py) · [Hardware and procedure](benchmarks/4090-p8/REPORT.md) · [Recalculate offline](benchmarks/README.md#verify-the-recorded-runs)

## Inside the core

Link `libcontext` into the inference process. Give it token IDs and a buffer of serialized state. When the prompt returns, the engine can restore the longest saved prefix from RAM, a local file or a peer. The engine owns the live tensors and decides when to release them.

| Layer | Implementation | Responsibility |
|---|---|---|
| Engine adapters | [llm.asm](llm-asm/) · [llama.cpp](llama-cpp/) | Choose a valid boundary, serialize state and resume inference. |
| Checkpoint core | [x86-64 NASM](src/context.asm) · [C ABI](context.h) | Match the longest saved prefix, evict by LRU and validate each record. |
| Persistence | [Files](src/storage.inc) · [Async reads](src/async.inc) · [Peers](src/peer.inc) | Keep records in RAM, restore from disk or fetch over a connected socket. |
| Optional page store | [NASM and freestanding C11](docs/paged.md) · [CUDA adapter](docs/tiering.md) | Share pages across branches and move them between files, host RAM and device memory. |

The base library calls Linux directly. With NASM 2.16.01 and GNU ld 2.42, its `.text` section measured **4,167 bytes**. The complete `libcontext.so.1` file was **23,640 bytes** with no `DT_NEEDED` entries. Those sizes exclude checkpoint data, the page store and the engines.

## Quick start

On Linux x86-64, install GNU Make, NASM, GNU binutils and Python 3.9+. This example uses synthetic state and a temporary directory. No model or GPU is required.

```sh
git clone https://github.com/JayYun98/context.asm.git
cd context.asm
make -s demo
```

![The first lookup misses. A different suffix reuses four tokens in RAM. A fresh cache restores them from disk. Changing the prefix causes a miss.](docs/assets/prefix-demo.svg)

Build the library and inspect it locally:

```sh
make
size -A build/libcontext.so.1
readelf -d build/libcontext.so.1
```

[Embed the C library](docs/cache.md#save-and-restore-a-prefix) · [Use Python or Rust](docs/paged.md#create-a-branch) · [Run the GPU overlay](llm-asm/README.md) · [Use Docker on a Mac](llama-cpp/README.md#reuse-a-build-with-docker)

## Try it with llama.cpp

The llama.cpp CPU adapter can also checkpoint a running generation. It saves the pending token, RNG state and sampler history alongside the model state. The next process continues sampling without evaluating the previous output again.

[Build the adapter and fetch Stories15M](llama-cpp/README.md#build) once. Run these commands from the repository root. Each generation command starts its own worker. The snapshot keeps the original stop point.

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

For a long job, add `--every 64` to publish a recovery point every 64 tokens. Press **Ctrl+C** to save at a token boundary. Run `tools/ctx sessions` in another terminal with the same `CTX_SESSIONS` to pause, snapshot or branch.

## Benchmarks

### One card, more weights than VRAM

A separate [Qwen4 Ultra runner](q4/README.md) ran **26.15 GiB** of model weights on a **23.99 GiB RTX 4090**. It keeps the experts in pinned host RAM, copies hot experts to VRAM and can lend GPU memory to the growing KV cache.

| INT8 KV · prompt tokens | context.asm expert pool | Strata ElasticExperts |
|---:|---:|---:|
| 1,115 | 128.17 tok/s | 120.59 tok/s |
| 4,075 | 125.52 tok/s | 113.66 tok/s |
| 16,075 | 116.20 tok/s | 106.37 tok/s |

Both builds used the [same generation loop](q4/runner.cpp) and Strata v0.2.30 CUDA kernels. Prefix caching was off. Rates are medians of five warm runs over 99 decode intervals. Across INT8 and FP16 validation and timing runs, all **4,000 paired IDs matched**. [Full comparison and limits](benchmarks/README.md#qwen4-on-an-rtx-4090)

### Returning to a prompt

When a user switches from prompt A to B and back to A, the engine can restore A before sampling. On Qwen3.5, a RAM hit cut time to the first token from **6,452 ms to 3.55 ms**. Generating all 64 tokens took 6.68 s instead of 12.97 s. Decode stayed near 10 tokens/s.

These are medians from six rotations on an Apple M5 Pro running Linux x86-64 in Docker, one CPU thread. Off, RAM, File and Restart measure milliseconds to the first token **after model load**. Restart opens a new process. The OS can cache file reads. The last column measures tokens per second after the first token.

| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |
|---|---:|---:|---:|---:|---:|---:|
| Stories15M Q8_0 | 142/142 | 117.08 | 1.74 | 2.33 | 3.69 | 332.74 / 333.45 |
| Mamba 130M F16 | 135/135 | 1,255.15 | 1.52 | 2.29 | 3.99 | 67.32 / 68.63 |
| Qwen3.5 0.8B Q4_K_M | 135/135 | 6,452.28 | 3.55 | 8.61 | 17.06 | 9.80 / 9.44 |
| Qwen3.5 0.8B Q4_K_M, chunk32 | 128/135 | 6,492.11 | 471.90 | 482.39 | 499.95 | 9.83 / 9.75 |

All 38,400 IDs in this comparison matched their controls. A separate [pressure test](benchmarks/p21-p28/REPORT.md#checkpoint-churn-and-restarts) matched **1,777,664 generated IDs** across 77 restarts and 10,586 evictions. [Why exact prompts are the default](benchmarks/p21-p28/REPORT.md#why-exact-prompt-matching-is-the-default)

<details>
<summary>CPU generation restart: timing and token parity</summary>

### Restarting during generation

Across Stories15M, Mamba 130M and Qwen3.5 0.8B, **7,936 of 7,936 token IDs matched** the uninterrupted controls. That includes all **3,129 IDs sampled after restart**. We ran 30 short trials with greedy and seeded sampling, plus one 4,096-token Stories15M trial.

Both speed columns measure the same 74 intervals between IDs 54 and 128. The last column includes starting the worker, hashing and loading the GGUF, reading the checkpoint and generating the first new ID. Values are medians of five trials on an Apple M5 Pro running Linux x86-64 in Docker, one CPU thread.

| Model | Sampler | Continuous tok/s | Resumed tok/s | Restart to next ID |
|---|---|---:|---:|---:|
| Stories15M Q8_0 | Greedy | 520.54 | 515.30 | 178 ms |
| Stories15M Q8_0 | Seed 321 | 503.28 | 492.05 | 183 ms |
| Mamba 130M F16 | Greedy | 93.44 | 96.47 | 1,034 ms |
| Mamba 130M F16 | Seed 321 | 91.33 | 90.45 | 1,062 ms |
| Qwen3.5 0.8B Q4_K_M | Greedy | 12.45 | 12.37 | 2,226 ms |
| Qwen3.5 0.8B Q4_K_M | Seed 321 | 13.32 | 13.77 | 2,174 ms |

A fresh process takes time to load the model. In the seeded Qwen run, the median state restore took 6.22 ms, but the next ID arrived after 2.17 s. The split run took 14.73 s overall versus 12.78 s uninterrupted. [Timing ranges, page writes and raw IDs](benchmarks/p29-p37/REPORT.md) explain the tradeoff.

</details>

### Check the results without a GPU

From the repository root, use Python 3.9+ and Make to compare the recorded arrays and recompute the tables:

```sh
python3 benchmarks/4090-p8/summarize.py
make -s test-report
```

## More in this repository

- [Named sessions](docs/sessions.md) — snapshot, branch and move a generation, or save an idle llama-server slot.
- [DeepSeek 4.1 Flash](ds41/README.md) — load verified GGUF ranges on demand. The [4090 replay](benchmarks/README.md#deepseek-on-an-rtx-4090) covers one fixed input.
- [UEFI storage](uefi/README.md) — write a checkpoint through EFI Block I/O and recover it after a cold boot in QEMU.
- [Integration choices](docs/README.md#where-contextasm-fits) — compare the roles of context.asm, LMCache, Mooncake and MoRI.

[Documentation](docs/README.md) · [Benchmarks and logs](benchmarks/README.md) · [Contributing](CONTRIBUTING.md) · [Issues](https://github.com/JayYun98/context.asm/issues) · [Source notices](docs/README.md#source-notices)
