# Run llama.cpp on CPU

The [adapter](checkpoint.cpp) links to the public [context.asm C ABI](../context.h) and llama.cpp's sequence API. The example uses one causal decoder sequence and a single GGUF. It runs on Linux x86-64 with no GPU or background service.

## Build

Install GNU Make, binutils, NASM, GCC with C++17 support, CMake, Ninja, Git, curl, GNU coreutils and Python 3.9+. If you are already in the context.asm checkout, skip the first two lines. If you have the pinned source at `build/llama`, skip the second clone. The build uses CPU only.

```sh
git clone https://github.com/JayYun98/context.asm.git
cd context.asm
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp build/llama
git -C build/llama checkout --detach 4fd791031e645eb8627aeac5fcc720a0826fe276
make -C llama-cpp
```

Override `LLAMA_SRC`, `LLAMA_BUILD` or `JOBS` on the make command if needed. Paths are relative to `llama-cpp/`. The driver links the static cache core and loads the llama.cpp shared libraries from the build directory. Keep that build together. The SHA-256 and JSON code come from the pinned engine's vendor directory.

Download the sample model and verify its checksum:

```sh
curl -fL 'https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q8_0.gguf' -o build/stories.gguf
echo '2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6  build/stories.gguf' | sha256sum -c -
```

Expect `build/stories.gguf: OK`. To continue after stopping a worker, [run the session example](../examples/README.md). For prompt reuse before sampling, continue below.

## Try A → B → A

```sh
build/ctx-llama build/stories.gguf build/my-cache 12 <<'EOF'
Once upon a time, a little girl named Lily had a big red ball.
A tiny purple bird lived inside an old clock.
Once upon a time, a little girl named Lily had a big red ball.
Once upon a time, a little girl named Lily had a big red ball.
EOF

echo 'Once upon a time, a little girl named Lily had a big red ball.' | build/ctx-llama build/stories.gguf build/my-cache 12
```

With an empty directory the first process reports `cold → cold → file → ram`. The second process reports `file`. A single RAM slot forces B to evict A. Eight files retain both. A hit restores all 18 prompt tokens and the unsampled next-token logits. No generated answer is stored.

## Reuse a build with Docker

For a Mac or another host with Docker, first run the Linux build above. Then package the worker, the engine and page libraries, and the CLI:

```sh
make -C llama-cpp runtime
```

Copy the entire `build/ctx-runtime/` directory to the host. For a second package, pass `RUNTIME=/path/to/new-directory`. The libraries can still refer to the original build directory. The [launcher](run-container) verifies the package checksums and sets `LD_LIBRARY_PATH` to the mounted package for that process.

Choose an existing Linux amd64 image with glibc, libstdc++, `/bin/sh` and GNU `sha256sum`, such as the image used to compile the worker.

```sh
export CTX_IMAGE=your-local-build-image
echo 'Once upon a time, a little girl named Lily had a big red ball.' |
  build/ctx-runtime/run-container build/stories.gguf build/example 64 demo --paged --stats
tools/ctx top build/example --once
```

Run it twice with the same cache directory. Each invocation starts a new process, so the second reports `file`. Use `-` for the cache directory and omit `--paged --stats` to run a control. The launcher checks the executable and library hashes before inference. It disables networking, never pulls an image and mounts the model and runtime read-only. Only the chosen inference cache directory is mounted for writes. Keep it separate from the runtime and weights. Docker mount paths here cannot contain commas.

With Python 3.9+ in the image, use `--session MODEL STORE COMMAND` for named checkpoints. Each command starts a new container. Supply `-` instead of the model for commands that only read or change the store.

```sh
run=build/ctx-runtime/run-container
"$run" --session build/stories.gguf build/stories run --session story --prompt 'Once upon a time,' \
  --seed 321 --temperature 0.95 --repeat 1.08 --tokens 53
"$run" --session - build/stories snapshot story before
"$run" --session build/stories.gguf build/stories resume story --tokens 75
"$run" --session - build/stories sessions --once
```

For a store that is no longer in use, these commands mount only the runtime and cache, both read-only. They require Python 3.9 or newer in the same image:

```sh
build/ctx-runtime/run-container --inspect build/example
build/ctx-runtime/run-container --verify build/example --json
build/ctx-runtime/run-container --estimate build/example
```

## Keep A and B in memory

The same driver can split each checkpoint into pages. Use a new directory. The commands below run four prompts, show the last live snapshot and verify the saved files after the driver exits.

```sh
build/ctx-llama build/stories.gguf build/pages 64 demo --paged --stats <<'EOF'
Once upon a time, a little girl named Lily had a big red ball.
A tiny purple bird lived inside an old clock.
Once upon a time, a little girl named Lily had a big red ball.
Once upon a time, a little girl named Lily had a big red ball.
EOF
tools/ctx top build/pages --once
tools/ctx verify build/pages
```

Expect `cold → cold → ram → ram` with the default budget. The driver writes each new checkpoint to disk on admission. Leave the directory in place and run again with `--ram-bytes 0` to read every checkpoint from the file. File hits can come from the OS page cache.

The last request in this [recorded run](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/demo.stats.json) reused all 18 prompt tokens. The snapshot age changes each time you inspect it.

```text
context.asm    snapshot    39h ago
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

Run `tools/ctx top build/pages` in a second terminal for live updates. Press Space to pause and `q` to quit. To see the example without installing a model, run `make benchmark-data` and then `tools/ctx top build/recorded/prompts/demo.stats.json --once`.

### Page store options

| Option | Default | Effect |
|---|---:|---|
| `--slots` | 8 | Maximum committed keys in the store. |
| `--page-bytes` | 65536 | A power of two from 4096 to 1048576. |
| `--record-limit` | 134217728 | Maximum portable record, including the key and header. |
| `--ram-bytes` | 67108864 | Bytes for retained pages. Set to zero for file only. |
| `--storage-bytes` | 536870912 | Budget for live unique file pages. |
| `--lookahead` | off | Read the next prompt line and submit its missing pages before decoding the current response. Use finite input. |
| `--io` | `auto` | Prefer `io_uring` and fall back to a child process. `worker` and `ring` select one backend. |
| `--stats` | off | Publish `ctx.stats.json` at the end of each request. |

The flags above require `--paged`. Supply unsigned decimal byte counts. You can change the RAM budget and I/O policy when you reopen the store. Keep the page size, slot count, record limit and effective file budget fixed. [Repack to change them](../docs/paged.md#inspect-and-migrate).

## Keep the prefill shape reproducible

The CPU profile runs one sequence on one thread, with 512 context positions. `--boundary` applies to the control, v1 and paged paths.

| Setting | Saved state | When a prompt gets longer |
|---|---|---|
| `auto` or `prompt` | Entire sequence and the final unsampled float logits | Require an exact key. Compute an extended prompt from the start. |
| `chunk32` | Sequence at a multiple of 32 strictly below the prompt length | Reuse aligned chunks. Run the remaining 1 to 32 tokens for an exact repeat. |

The default preserves one full prefill. Splitting it changed generated IDs even when no bytes were saved. With Stories15M, reusing 37 tokens of [a baker story](../tools/ctx_workload.py) changed ID 60 on an extension. Splitting at the last prompt token also changed Qwen3.5. Exact hits restore logits for the entire vocabulary before selection. A fresh request with a different ending computes its own distribution.

Choose `--boundary chunk32` for extensions. The cache and the control must both use that flag: the driver sets `n_ubatch=32` instead of 512. Their outputs can differ from the default profile. Prompts of 32 tokens or fewer have no reusable full chunk with a remaining suffix. Older `suffix` checkpoints used an arbitrary split. Use a fresh directory when switching to either policy; converting the outer file layout cannot change the prefill that produced the payload.

Use one private directory for each model, engine build, boundary policy and namespace. The driver hashes these inputs, including the tokenizer inside the GGUF. Keep the model and linked libraries immutable. A namespace separates compatible records. It does not authenticate them. Load serialized model state only from trusted writers.

## Price restores and save intermediate cuts

Use the paged CPU driver with `--boundary chunk32` and no lookahead.
These flags are optional. The numbers here exercise the policy; substitute
prices measured on the target engine and in the same unit.

```sh
build/ctx-llama build/stories.gguf build/edits 16 demo --paged --boundary chunk32 \
  --checkpoint-at 32 --tier-costs 1 3 1000 --admit 2 3 1
```

- Repeat `--checkpoint-at N` for additional cut points at 32, 64, …, 480.
  The driver sorts and deduplicates positions, skipping cuts already passed
  or beyond this prompt's last safe boundary. It still considers the last
  boundary. Each capture saves a complete engine state at its own position.
- `--batch-bytes N` with `--checkpoint-at` stages multiple positions from
  one request for [group publication](../docs/paged.md#group-writes).
  Set a staging budget of 1 to 134217728 bytes. Both the sum of records
  and the page-rounded payloads must fit. Slot or byte pressure flushes
  the earlier group; an oversized individual state uses direct capture.
  Buffers are temporary and separate from retained RAM. Admission also
  considers the earlier staged cuts. Inspect `publications` for the number
  of successful catalog updates, including individual writes. A nonzero
  `disk_status` stops subsequent saves for this request. Earlier groups
  can remain visible. Check status even if the publication count is positive.
- `--tier-costs RAM FILE TOKEN` sets a price per RAM page, per file page and
  per token of prefill. The [planner](../docs/tiering.md#choose-a-complete-prefix)
  picks a complete cut or zero. A failed exact restore clears state and
  prefills from the beginning. Declining an expensive hit does not rewrite it.
- `--admit HITS WRITE RETAIN` requires prices. Compare a predicted number
  of returns to this position against a one-time write and retention price
  per page. Estimate a RAM hit if the whole state fits, otherwise a file hit.
  Save only if the expected gain over the current best alternative exceeds
  both charges. This estimate ignores deduplication, future evictions and
  storage contention. A zero return count disables new saves.
- Compare `plan.tokens` with actual `reused`. The plan's restore, total and
  cold values are estimates. `saved_at` lists accepted positions,
  `skipped_at` records deliberate omissions. `saved_bytes` sums accepted
  payloads, `capture_us` includes the admission work, and `disk_status`
  preserves the first storage error. Inspect `cache.written_bytes` separately.

The [two-process trace](../benchmarks/switch/run.py) compares this example
against the default last cut, one-slot pressure, file only and cache off.

## Read a response

```text
ctx-llama MODEL.gguf CACHE_DIR|- [TOKENS] [NAMESPACE] [--boundary auto|prompt|chunk32] [--paged ...]
```

Send one text prompt per line. The driver prints one JSON object per prompt. Use `-` as the directory for a cache-off control. Each response has 1 to 256 greedy IDs, default 32. Generation continues across end tokens. Compare the entire `ids` array. The `text` field is for display.

- `target` is the chosen checkpoint boundary. `reused + prefill_tokens` equals `prompt_tokens`. `saved_bytes` counts a new payload. `restored_bytes` counts the state the engine accepted. A nonzero `disk_status` indicates a failed or uncertain write.
- `source` is `off`, `cold`, `ram`, `file`, `device`, `mixed` or `rejected`. A mixed read assembled one checkpoint from multiple tiers. This CPU driver does not register a device.
- `ttft_us` includes memory reset, any wait for prefetch, restore, prefill, capture, submission of the next read and the first greedy selection. It excludes startup, model hashing, tokenization and printing. `generation_us` ends at the last selection. `decode_tps` measures the remaining `steps - 1` tokens and is null for a single step.

Run `tools/ctx certify build/ctx-llama build/stories.gguf --report build/stories.json` to [check a full replay](../docs/certification.md). Use `make -C llama-cpp test-hybrid MODEL=/path/to/Qwen3.5-0.8B-Q4_K_M.gguf` to exercise both hybrid policies.

## Use the adapter in another program

1. Check `context_asm::supported(ctx)` before splitting prefill. Use one dedicated context with one sequence and positions starting at zero. Create the cache using a domain covering **all** model parts, execution options, tokenizer, adapters, serialization revision and trust boundary.
2. For exact prompts, call `restore_prompt` with the full key. Use its returned scores or run the entire prefill and `capture_prompt` before sampling. For suffix reuse, call `restore(ctx, cache, ids, count)` once per request. It clears the sequence. A hit directly consumes a borrowed view of the longest saved prefix strictly shorter than the prompt. A cold miss or a rejected engine payload resumes at zero. A rejected payload clears any partially restored state.
3. Process tokens from `hit.tokens` to the chosen boundary. Call `capture` only when the engine holds exactly that prefix. Check `cc_status` after admission. Finish the suffix, request logits and sample. See [the driver](main.cpp) for a working loop.

The engine defines the sequence bytes. They can include attention or recurrent state. The prompt adapter serializes into core scratch and restores from a validated RAM slot. The core copies on admission. The engine may also copy.

The prompt driver stops at the input boundary. Use [named sessions](../docs/sessions.md) to preserve the sampler and RNG during generation. Neither mode saves external tools or speculative execution state.

[Current CPU results and reproduction](../benchmarks/prompts/REPORT.md) · [Earlier whole-record results](../benchmarks/cpu-v1/REPORT.md)

## Verify GPU resume

The optional `ctx-llama-gpu` worker runs a single decoder on a GPU and samples on the host. Use the pinned source and Stories15M model above. On Linux x86-64 with a CUDA toolchain and supported device:

```sh
make paged
cmake -S build/llama -B build/llama-gpu -G Ninja -DGGML_CUDA=ON \
  -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build/llama-gpu --target llama -j 4
make -C llama-cpp gpu-worker LLAMA_BUILD=../build/llama-gpu
make test-gpu-resume MODEL=build/stories.gguf
```

On Apple Silicon, use a compatible Metal build. Keep the pinned source for vendor headers. For example with Homebrew libraries and a running Linux amd64 container named `ctx-native` containing this checkout at `/work/repo` with `make paged` completed:

```sh
make -C llama-cpp gpu-worker GPU_PREFIX=/opt/homebrew/opt/llama.cpp \
  GPU_GGML=/opt/homebrew/opt/ggml GPU_LIB=/opt/homebrew/opt/llama.cpp/lib \
  GPU_GGML_LIB=/opt/homebrew/opt/ggml/lib GPU_EXT=dylib
make test-gpu-resume MODEL=build/stories.gguf GPU_CONTAINER=ctx-native
```

Only the checkpoint round trip runs inside the container. The [test](../tests/gpu_resume.py) launches separate generation processes for an uninterrupted control, a pause, a resume and a deliberately wrong RNG state. Each step must complete a matrix product on the selected GPU. The worker rejects a missing backend. Its execution profile separates GPU state from CPU sessions.

On an Apple M5 Pro with Metal and Stories15M Q8_0, **53 + 75 matched all 128 IDs**. A second run (`--steps 97 --cut 32` on the Python script) matched **97/97**. Both ended with the same host MT19937 state as their controls. Replacing only the saved RNG state changed the continuation in both runs. These checks use seed 321, temperature 0.95, top-k 40 and repetition penalty 1.08. They do not test CUDA, device-side sampling, or portability between GPUs. The observation callback synchronizes work; use this test for correctness, not throughput.
