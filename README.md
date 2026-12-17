# context.asm

**A daemonless, zero-dependency checkpoint library for LLM inference on Linux x86-64.**

Link the NASM core into an engine. Give it token IDs and the state needed to resume at that boundary. It finds the longest complete checkpoint in RAM or on disk, even after a restart. You can also send a checkpoint over a connected socket.

The engine defines the state. A Transformer might save keys and values. A recurrent model needs a different set of tensors. Both work with the same [C ABI and file format](docs/cache.md). The optional engine adapters have their own build requirements.

## Resume real prompts on CPU

First [build the llama.cpp adapter and fetch Stories15M](llama-cpp/README.md). Run one prompt twice in separate processes. A fresh cache saves the prefix on the first run. The second restores it and evaluates the last prompt token to get fresh logits.

```sh
prompt='Once upon a time, a little girl named Lily had a big red ball.'
echo "$prompt" | build/ctx-llama build/stories.gguf build/my-cache 12
echo "$prompt" | build/ctx-llama build/stories.gguf build/my-cache 12
```

[Run A → B → A](llama-cpp/README.md) · [Review raw IDs and reproduce the measurements](benchmarks/cpu-v1/REPORT.md)

| Model | Prefix reused | Cache off | RAM | File | File after restart |
|---|---:|---:|---:|---:|---:|
| Stories15M Q8_0 · attention | 141 / 142 | 82.762 ms | 2.021 ms | 3.239 ms | 17.377 ms |
| Mamba 130M F16 · recurrent | 134 / 135 | 897.205 ms | 12.324 ms | 12.734 ms | 26.530 ms |

Median time to first token over five requests per column on a single CPU thread under x86-64 translation on Apple silicon. Timing starts after model load and tokenization. File reads can hit the OS page cache. Across the two recorded runs, **all 2,432 generated IDs from 38 restored requests matched** the uncached outputs. Separate tests cover changed suffixes, loopback TCP migration and cold recovery from invalid state.

## Where context.asm fits

| Project | When to use it |
|---|---|
| **context.asm** | Embed checkpoint reuse in a Linux x86-64 engine. Save an opaque, complete prefix state and verify the same generated IDs after restart. The core links without libc. |
| [LMCache](https://github.com/LMCache/LMCache) | Integrate tiered KV reuse across CPU memory, local storage and remote backends in a serving stack. |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) | Share a distributed KV store and use the Transfer Engine to move data between serving instances. |
| [ROCm/MoRI](https://github.com/ROCm/mori) | Use MoRI-IO for transport and [UMBP](https://github.com/ROCm/mori/blob/main/src/umbp/doc/design-master-control-plane.md) for managed memory pools and SSD staging on the AMD stack. |

These are integration choices, not head-to-head benchmarks. The context.asm core uses a bounded slot scan, local files and caller-connected sockets. It has no distributed directory, RDMA backend or automatic GPU paging. It reuses work across requests within the model's context limit. The optional [CUDA runners](#run-a-model-larger-than-vram) manage model weights separately.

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

1. Create a cache with `cc_create`. Use a distinct 32-byte domain for each model, tokenizer, state format, and engine configuration.
2. For persistence, bind a private directory with `cc_bind`. Otherwise the cache uses RAM.
3. Call `cc_borrow` to read a validated view or `cc_match` to copy the state. Check the engine payload and resume at `hit.tokens`. On a miss, process the full prompt.
4. At a reusable boundary, call `cc_capture` to serialize into scratch or `cc_put` to store existing bytes. For file writes, check `cc_status` after admission.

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

For your own client, use [the binary pipe interface](llm-asm/README.md) with `--serve-abi --no-mtp --context-cache` and temperature zero. The [disk build](llm-asm/README.md#optional-disk-build) also supports [prefetch during generation](llm-asm/async.md).

### Run a model larger than VRAM

The [experimental DeepSeek 4.1 driver](ds41/README.md) adds SSD expert paging and persistent prefix checkpoints. The [1214 verification record](benchmarks/4090-ds41/REPORT.md) covers builds and I/O tests. Full-model speed and token parity are still unmeasured.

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
| `make test-abi` | C11 consumer, ELF dependencies, v1 symbols and a saved record from `d82ed06` |
| `make -C llama-cpp test MODEL=../build/stories.gguf` | CPU generation, prefix validation, process restart, suffix reuse, rejected state and TCP migration |
| `python3 benchmarks/cpu-v1/summarize.py` | Recheck saved token IDs and TTFT without an engine or model |
| `make integration` | The [llm.asm adapter](llm-asm/README.md) after installation, with simulated GPU transfers |
| `make -C llm-asm test-replay` | Replay the original and corrected Qwen4 GPU ID logs without a GPU |
| `make -C uefi test` | [Checkpoint storage before boot](uefi/README.md) in QEMU with OVMF and mtools |

Use the disk fixture from `make integration` only for tests. For real models, [build with a private cache domain](llm-asm/README.md#optional-disk-build).
