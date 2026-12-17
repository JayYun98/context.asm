# context.asm

**context.asm** lets an inference engine reuse work across prompts. It saves the engine's state in RAM or on disk. When a new prompt starts with the same tokens, the engine can resume from the longest matching checkpoint.

The cache is experimental. The core uses NASM and Linux x86-64 syscalls. A separate [CUDA runner](#run-a-model-larger-than-vram) shares GPU memory between model weights and the active KV cache.

## Try the cache without a GPU

On Linux x86-64, install GNU Make, NASM, GNU binutils, and Python 3.9 or later. Run the [demo](examples/prefix.py) from the repository root:

```sh
make -s demo
```

![Terminal output. The first request misses. A new suffix reuses four tokens from RAM. A fresh cache restores four from a file. Changing the fourth token causes a miss.](docs/prefix-demo.svg)

The demo saves a sample checkpoint for `11 22 33 44` in a temporary directory. Change the fifth token and only one token needs processing. Open a fresh cache and the same checkpoint loads from disk.

Change `44` to `99` and the first three tokens still match. The cache returns a miss because it has no saved state at token three.

## How to use context.asm

### Connect your inference engine

Run `make` to build the core. Link `build/context.o` into your engine or load `build/libcontext.so` through the [C API](context.h). Your engine chooses what to save. A hybrid model can require attention keys and values (KV), recurrent state, and convolution history.

1. Create a cache with `cc_create`. Use a distinct 32-byte domain for each model, tokenizer, state format, and engine configuration.
2. For persistence, bind a private directory with `cc_bind`. Otherwise the cache uses RAM.
3. Call `cc_match` with the next prompt's token IDs. Validate the returned state and resume at `hit.tokens`. On a miss, process the full prompt.
4. At a reusable boundary, call `cc_put` with the exact prefix IDs and state. For file writes, check `cc_status` after a successful put.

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
| `make integration` | The [llm.asm adapter](llm-asm/README.md) after installation, with simulated GPU transfers |
| `make -C uefi test` | [Checkpoint storage before boot](uefi/README.md) in QEMU with OVMF and mtools |

Use the disk fixture from `make integration` only for tests. For real models, [build with a private cache domain](llm-asm/README.md#optional-disk-build).
