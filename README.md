# context.asm

**A daemonless checkpoint library for LLM inference on Linux x86-64.**

Give the library a sequence of token IDs and the bytes your engine needs to resume. When a user returns to an earlier conversation, restore the saved state and evaluate only the remaining prompt. A checkpoint can outlive the process that made it.

The engine owns the tensor layout. One checkpoint might hold attention keys and values. Another might also need recurrent state, convolution history or the logits for the next token. Both use the same [C ABI](context.h) and [portable record](docs/cache.md).

| Build | Choose it for |
|---|---|
| `make` | The NASM core. Whole checkpoints in RAM, local files and connected sockets. |
| `make paged` | The same core with a [page store](docs/paged.md). Share identical pages, fork a checkpoint, prefetch missing pages and mirror hot state on a device. |

Both libraries link without libc. The page store adds freestanding C11 and Linux headers at build time. [Python and Rust clients](docs/paged.md#create-a-branch) use the same native store.

## Stop a generation and resume it

[Build the CPU adapter and download Stories15M](llama-cpp/README.md#build). Start in the project root with a new directory. These commands run the model in **two different processes**. The second reads the saved state and samples 75 more tokens.

```sh
export CTX_SESSIONS="$PWD/build/story-sessions"
tools/ctx run build/stories.gguf --session story --prompt 'Once upon a time,' \
  --seed 321 --temperature 0.95 --repeat 1.08 --tokens 53
tools/ctx snapshot story before
tools/ctx resume story --model build/stories.gguf --tokens 75
tools/ctx sessions --once
```

```text
context.asm   Sessions    2

   Name                                   State      Tokens    MiB    Head
>  before                                 snapshot       53    0.4    ab25b2a1
   story                                  paused        128    0.9    fa0fd513
```

Use `tools/ctx sessions` in a second terminal. Press `p` to pause after a token, `s` for a snapshot of the last save or `b` to branch. Each name points to a durable checkpoint. A branch shares pages until it changes. For a long job, add `--every 64` to keep a recovery point if the process dies.

[Session CLI and Python SDK](docs/sessions.md) · [Move to another host](docs/sessions.md#move-a-session) · [Save a llama-server slot](docs/sessions.md#save-a-llama-server-slot) · [Mac and Docker](llama-cpp/README.md#reuse-a-build-with-docker)

### Does resuming change the output?

We compared all 128 token IDs with uninterrupted runs. We stopped at 53, exited and restored in a new process. **3,840/3,840 IDs matched** across 30 trials, including all 2,250 IDs after restart. A separate Stories15M run stopped at 3,217 and matched all 4,096 IDs, including the remaining 879.

Both speed columns measure the same 74 intervals between IDs 54 and 128. The last column includes starting the worker, hashing and loading the GGUF, reading the checkpoint and generating the first new ID. Values are medians of five trials on an Apple M5 Pro running Linux x86-64 in Docker, one CPU thread.

| Model | Sampler | Continuous tok/s | Resumed tok/s | Restart to next ID |
|---|---|---:|---:|---:|
| Stories15M Q8_0 | Greedy | 520.54 | 515.30 | 178 ms |
| Stories15M Q8_0 | Seed 321 | 503.28 | 492.05 | 183 ms |
| Mamba 130M F16 | Greedy | 93.44 | 96.47 | 1,034 ms |
| Mamba 130M F16 | Seed 321 | 91.33 | 90.45 | 1,062 ms |
| Qwen3.5 0.8B Q4_K_M | Greedy | 12.45 | 12.37 | 2,226 ms |
| Qwen3.5 0.8B Q4_K_M | Seed 321 | 13.32 | 13.77 | 2,174 ms |

A fresh process takes time to load the model. In the seeded Qwen run, the median state restore took 6.22 ms, but the next ID arrived after 2.17 s. The split run took 14.73 s overall versus 12.78 s uninterrupted. [Timing ranges, page writes and raw IDs](benchmarks/p29-p37/REPORT.md) explain the tradeoff. Run `make test-session-report` to check the results offline.

## Reuse a prompt

[Build the llama.cpp adapter and fetch Stories15M](llama-cpp/README.md#build). On a Mac, you can [run a packaged build in Docker](llama-cpp/README.md#reuse-a-build-with-docker). Start with an empty cache directory. These four lines switch from conversation A to B, return to A, then repeat A.

```sh
build/ctx-llama build/stories.gguf build/pages 64 demo --paged --stats <<'EOF'
Once upon a time, a little girl named Lily had a big red ball.
A tiny purple bird lived inside an old clock.
Once upon a time, a little girl named Lily had a big red ball.
Once upon a time, a little girl named Lily had a big red ball.
EOF
tools/ctx top build/pages --once
```

The driver reports `cold → cold → ram → ram`. On the last request it restores all 18 prompt tokens and their unsampled next-token logits. This is the [recorded snapshot](benchmarks/p21-p28/demo.stats.json):

```text
context.asm    latest    0s ago
#4  ram   18/18 reused   0 evaluated
TTFT 0.20 ms    Lookup 0.15 ms    Decode 307.6 tok/s

Device   off
RAM      [+...........................]   512 KiB /   64 MiB
File     [+...........................]   512 KiB /  512 MiB

Hits     2/4    RAM 2    File 0    Device 0    Mixed 0
Saved    2 checkpoints    8/8 unique pages    0 evicted
Reuse    36 tokens    0 prefetched this request
File     0 B read    453 KiB written
```

Run `tools/ctx top build/pages` in a second terminal for live updates. Press Space to pause and `q` to quit. To see the example without installing a model, run `tools/ctx top benchmarks/p21-p28/demo.stats.json --once`.

Start a new process using the same directory. Expect `source: file`. Once it exits, verify the store and estimate how much space a different page size would use.

```sh
echo 'Once upon a time, a little girl named Lily had a big red ball.' |
  build/ctx-llama build/stories.gguf build/pages 64 demo --paged
tools/ctx verify build/pages
tools/ctx estimate build/pages
```

Page sharing depends on the state layout. With four prompts that differed by one word, 4 KiB pages saved 61.48% on Stories15M and 4.91% on Qwen3.5, including the index. Mamba shared no pages across prompts and grew by 0.51%. [Compare page sizes](benchmarks/p21-p28/REPORT.md#how-much-does-a-shared-prompt-save).

[All driver flags](llama-cpp/README.md#keep-a-and-b-in-memory) · [Branch a checkpoint](docs/paged.md#create-a-branch) · [Migrate a directory](docs/paged.md#inspect-and-migrate) · [Certify an engine](docs/certification.md)

## Generated tokens and speed

Three GGUF models exercise attention, recurrence and hybrid state. We checked both exact prompts and aligned prefixes on all three. Across [six engine checks](benchmarks/p21-p28/REPORT.md#prefix-extension), 99 restored requests produced **6,336 out of 6,336 matching IDs**. Each run compares all 64 generated IDs against its cache-off control, including the final ID.

For the separate speed test, we switched from A to B and back to A. All **38,400 generated IDs** in 600 requests matched the controls, including all 16,896 IDs from restores. The table shows medians over six rotations on a local Apple M5 Pro, running Linux x86-64 in Docker with one CPU thread.

Off, RAM and File show time to first token (ms) on the return to A. Restart reads A in a fresh process after the model loads. Reused counts prompt tokens. Decode measures the next 63 tokens in tokens/s. The OS can serve file reads from memory.

| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |
|---|---:|---:|---:|---:|---:|---:|
| Stories15M Q8_0 | 142/142 | 117.08 | 1.74 | 2.33 | 3.69 | 332.74 / 333.45 |
| Mamba 130M F16 | 135/135 | 1,255.15 | 1.52 | 2.29 | 3.99 | 67.32 / 68.63 |
| Qwen3.5 0.8B Q4_K_M | 135/135 | 6,452.28 | 3.55 | 8.61 | 17.06 | 9.80 / 9.44 |
| Qwen3.5 0.8B Q4_K_M, chunk32 | 128/135 | 6,492.11 | 471.90 | 482.39 | 499.95 | 9.83 / 9.75 |

For Qwen3.5, generating all 64 tokens took **12.97 s with the cache off and 6.68 s on a RAM hit**. Skipping prefill accounts for the gain. Decode speed stayed near 10 tokens/s. On a miss, writing the checkpoint took extra time.

The [pressure run](benchmarks/p21-p28/REPORT.md#checkpoint-churn-and-restarts) covered all 16 page size and RAM budget combinations per profile. Across 77 restarts and 10,586 evictions, all **1,777,664 generated IDs** matched. Of these, 1,094,912 came from restored requests. Recheck the saved evidence with `make test-report`.

[All modes, timing ranges, token IDs and reproduction steps](benchmarks/p21-p28/REPORT.md)

Splitting a prompt at an arbitrary token can change the answer. We saw this on both Stories15M and Qwen3.5, even without serialization. The driver defaults to **exact matches**: save the whole prompt state and the logits before selecting a token. For different prompts with a common prefix, use `--boundary chunk32` on both the control and the cache. [Why the boundary matters](benchmarks/p21-p28/REPORT.md#why-exact-prompt-matching-is-the-default).

[Earlier whole-record CPU measurements](benchmarks/cpu-v1/REPORT.md)

## Where context.asm fits

| Project | When to use it |
|---|---|
| **context.asm** | Embed checkpoint reuse in a Linux x86-64 engine. Share complete checkpoints and verify every generated ID after restart. |
| [LMCache](https://github.com/LMCache/LMCache) | Integrate tiered KV reuse across CPU memory, local storage and remote backends in a serving stack. |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Share a distributed KV store and use the Transfer Engine to move data between serving instances. |
| [ROCm/MoRI](https://github.com/ROCm/mori) | Use MoRI-IO for transport and [UMBP](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-master-control-plane.md) for managed memory pools and SSD staging on the AMD stack. |

These are integration choices, not head-to-head benchmarks. The context.asm core uses a bounded slot scan, local files and caller-connected sockets. The engine supplies device buffers and copy callbacks. The store chooses hot pages and checks downloaded bytes. The core has no distributed directory or RDMA transport. It reuses work across requests within the model's context limit. The optional [CUDA runners](#run-a-model-larger-than-vram) manage model weights separately.

## Try the cache without a model

On Linux x86-64, install GNU Make, NASM, GNU binutils, and Python 3.9 or later. Run the [demo](examples/prefix.py) from the repository root:

```sh
make -s demo
```

![Terminal output. The first request misses. A new suffix reuses four tokens from RAM. A fresh cache restores four from a file. Changing the fourth token causes a miss.](docs/prefix-demo.svg)

The demo saves a sample checkpoint for `11 22 33 44` in a temporary directory. Change the fifth token and only one token needs processing. Open a fresh cache and the same checkpoint loads from disk.

Change `44` to `99` and the first three tokens still match. The cache returns a miss because it has no saved state at token three.

## How to use context.asm

### Connect your inference engine

Run `make` to build the core. Link `build/libcontext.a` or use `build/libcontext.so.1` through the [C API](context.h). Install with `make install PREFIX=/usr/local`. A hybrid model can require attention keys and values (KV), recurrent state, and convolution history.

1. Create a cache with `cc_create`, or link `build/libcontext-paged.a` and call `cc_create_paged`. Use a distinct 32-byte domain for each model, tokenizer, state format, and engine configuration.
2. For persistence, bind a private directory with `cc_bind`. Otherwise the cache uses RAM.
3. Call `cc_borrow` to read a validated view or `cc_match` to copy the state. Check the engine payload and resume at `hit.tokens`. On a miss, process the full prompt.
4. At a reusable boundary, call `cc_capture` to serialize into scratch or `cc_put` to store existing bytes. For file writes, check `cc_status` after admission.

For GPU mirrors, [queue page transfers](docs/tiering.md) with `cc_transfer_submit`. Reap each ticket before resizing the CUDA allocation. Set live RAM, device and file budgets with `cc_tier_limits`. An engine can compare restore and recompute costs before prefetching a checkpoint.

See the [C example and cache reference](docs/cache.md) for memory limits, file reads, and peer transfers.

### Reuse Qwen4 prompts with llm.asm

Place a clone of [llm.asm](https://github.com/alesha-pro/llm.asm) next to this repository. The installer reads the pinned commit and patches a disposable copy. Set `MODEL` and `PLE` to the Qwen4 GGUF and its matching PLE shard.

```sh
sh llm-asm/install.sh
make build/context.o
make -C llm-asm all
python3 tests/gpu_parity.py llm-asm/build/ram/qwen35 "$MODEL" "$PLE" --gpu 0
```

The check sends prompts A, B, then A again on a supported NVIDIA GPU. Look for `cached=0` on the first two requests and a positive count on the third. The script compares the generated token pieces with a cold run.

For your own client, use [the binary pipe interface](llm-asm/README.md) with `--serve-abi --no-mtp --context-cache` and temperature zero. The [disk build](llm-asm/README.md#optional-disk-build) and [page store](llm-asm/README.md#use-the-page-store) also support [prefetch during generation](llm-asm/async.md).

### Run a model larger than VRAM

The [DeepSeek 4.1 driver](ds41/README.md) can fetch verified GGUF ranges on demand. On an RTX 4090, we staged 22.43 GB of DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL and fetched another 0.99 GB during inference. Eight offline requests and two prefix checkpoint runs reproduced the online result, `[20, 201, 20, 13]`. The seven warm offline requests had a median of **1.68 tok/s** over just three intervals each. The host exposed two usable CPUs. [Read the limited replay and CUDA results](benchmarks/p29-p37/REPORT.md#rtx-4090).

An [earlier diagnostic](benchmarks/4090-ds41/diagnostic-2026-12-20/README.md) compared context.asm, Project Maya and llama.cpp on another host. The [full 192-ID comparison](benchmarks/4090-ds41/REPORT.md) still needs the complete verified model.

Use `context-q4` for Qwen4 Ultra. It keeps a copy of every expert in pinned host RAM and places frequently used experts in VRAM. As the active KV cache grows, it can borrow GPU memory from the expert pool.

[Build the CUDA runner](q4/README.md#build-and-use) with Strata v0.2.30. Set `ULTRA` to the `.strata` file and `PLE_Q8` to the matching PLE GGUF. Run the four included prompts on CUDA device 0:

```sh
build/q4/context-q4 --model "$ULTRA" --ple-gguf "$PLE_Q8" \
	--prompts benchmarks/4090-p8/results/gate.csv --device 0 --gen 100 \
	--kv int8 --max-ctx 131072 --chunk 1024 --vram-reserve 1536
```

In the [recorded output](benchmarks/4090-p8/results/gate-int8-context-q4.log), `experts gpu=7195 host=3045` means 7,195 experts started in VRAM and 3,045 stayed in host RAM only. Each `row` prints the request index, input length, prefill seconds, decode tokens per second, total seconds, and generated token IDs.

To supply your own prompts, put one sequence of comma-separated token IDs on each line of the CSV. Omit spaces.

## RTX 4090 benchmark: context.asm vs Strata

The Qwen4-35B-A3B Ultra weights alone occupied **26.15 GiB** on disk. The test card had **23.99 GiB** of VRAM. Both builds used the [same generation loop](q4/runner.cpp) and Strata v0.2.30 CUDA kernels. We switched between the [context.asm expert pool](q4/pool.cpp) and Strata's `ElasticExperts`. Prefix reuse was off in both builds.

| KV format | Input tokens | context.asm (tok/s) | Strata (tok/s) | Decode rate change |
|---|---:|---:|---:|---:|
| INT8 | 1,115 | 128.17 | 120.59 | +6.29% |
| INT8 | 4,075 | 125.52 | 113.66 | +10.43% |
| INT8 | 16,075 | 116.20 | 106.37 | +9.24% |
| FP16 | 1,115 | 110.40 | 102.92 | +7.27% |
| FP16 | 4,075 | 122.17 | 107.17 | +14.00% |
| FP16 | 16,075 | 102.07 | 98.56 | +3.56% |

Each row shows the median of five runs after warmup. Each request generated 100 greedy tokens. Decode timing covered the 99 tokens after the first. **All 4,000 paired token IDs matched** across validation and timed runs.

Each pair ran sequentially on the same RTX 4090. The instance restarted between KV formats and received a different card. See the [full report](benchmarks/4090-p8/REPORT.md) for run order, ranges, prefill times, and reproduction steps.

Recalculate the results from the [saved logs](benchmarks/4090-p8/results) without a GPU:

```sh
python3 benchmarks/4090-p8/summarize.py
```

## Run the tests

| Command | What it checks |
|---|---|
| `make test` | Cache lookups, eviction, damaged records, asynchronous reads, expert placement, and loopback TCP |
| `make test-paged test-ring` | Page sharing, copy-on-write, fault recovery, device placement and async I/O |
| `make test-python test-rust` | Bindings, CLI, terminal and page format compatibility |
| `make test-cert` | Offline engine receipts and negative cases, no model needed |
| `make test-report` | Recompute the CPU tables, verify every replay group, and check the stored pressure trace offline |
| `make integration-paged` | Pinned llm.asm build, mock GPU and v1 migration |
| `make test-abi` | C11 consumer, ELF dependencies, v1 symbols and a saved record from `d82ed06` |
| `make test-sessions MODEL=build/stories.gguf` | Real session handoff, terminal controls, Ctrl+C, crash recovery and grammar replay with a built adapter |
| `make test-slots MODEL=build/stories.gguf SERVER=/path/to/llama-server` | Kill and restart the server. Check exact slot reuse and 48 IDs |
| `make test-cuda` | Pinned staging buffers, async transfers, pressure and reallocation on a visible NVIDIA GPU |
| `make -C llama-cpp test MODEL=../build/stories.gguf` | CPU generation, prefix validation, process restart, suffix reuse, rejected state and TCP migration |
| `python3 benchmarks/cpu-v1/summarize.py` | Recheck saved token IDs and TTFT without an engine or model |
| `make integration` | The [llm.asm adapter](llm-asm/README.md) after installation, with simulated GPU transfers |
| `make -C llm-asm test-replay` | Replay the original and corrected Qwen4 GPU ID logs without a GPU |
| `make -C uefi test` | [Checkpoint storage before boot](uefi/README.md) in QEMU with OVMF and mtools |

Use the disk fixture from `make integration` only for tests. For real models, [build with a private cache domain](llm-asm/README.md#optional-disk-build).
