# Resume a llama.cpp prompt on CPU

The [adapter](checkpoint.cpp) links to the public [context.asm C ABI](../context.h) and llama.cpp's sequence API. The example uses one causal decoder sequence and a single GGUF. It runs on Linux x86-64 with no GPU or background service.

## Build

Install GNU Make, binutils, NASM, GCC with C++17 support, CMake, Ninja, Git, curl and Python 3.9+. Start in the context.asm root with a fresh build directory. If you already have the pinned source, skip the clone.

```sh
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp build/llama
git -C build/llama checkout --detach 4fd791031e645eb8627aeac5fcc720a0826fe276
make -C llama-cpp
```

Override `LLAMA_SRC`, `LLAMA_BUILD` or `JOBS` on the make command if needed. Paths are relative to `llama-cpp/`. The driver links the static cache core and loads the llama.cpp shared libraries from the build directory. Keep that build together. The SHA-256 and JSON code come from the pinned engine's vendor directory.

## Try A → B → A

```sh
curl -fL 'https://huggingface.co/ggml-org/models/resolve/499bc8821c6b12b4e53c5bffcb21ec206f212d81/tinyllamas/stories15M-q8_0.gguf' -o build/stories.gguf
echo '2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6  build/stories.gguf' | sha256sum -c -

build/ctx-llama build/stories.gguf build/my-cache 12 <<'EOF'
Once upon a time, a little girl named Lily had a big red ball.
A tiny purple bird lived inside an old clock.
Once upon a time, a little girl named Lily had a big red ball.
Once upon a time, a little girl named Lily had a big red ball.
EOF

echo 'Once upon a time, a little girl named Lily had a big red ball.' | build/ctx-llama build/stories.gguf build/my-cache 12
```

With an empty directory the first process reports `cold → cold → file → ram`. The second process reports `file`. A single RAM slot forces B to evict A. Eight files retain both. The last prompt token runs again to produce logits, so a hit on the 18-token prompt restores 17 and runs one. No generated answer is stored.

```text
ctx-llama MODEL.gguf CACHE_DIR|- [TOKENS] [NAMESPACE]
```

One text prompt per line, one JSON result per prompt. Use `-` for an unsplit, cache-disabled baseline. The driver emits a fixed number of greedy IDs (1–256, default 32), even across end tokens. Compare `ids` for exact parity. The `text` field is for display. `ttft_us` covers memory reset through first greedy selection and includes any synchronous capture. It excludes startup, hashing, tokenization and printing. A nonzero `disk_status` indicates a failed or uncertain write even if RAM admission succeeded. `saved_bytes` is zero on a full hit, a single-token prompt or a failed capture.

The driver uses one CPU thread, 512 context positions, and a 128 MiB **per-record** ceiling. It hashes the model contents (including tokenizer), engine build, fixed execution profile and namespace. Treat the model and linked libraries as immutable. Use a separate private directory per domain and one writer at a time. Never accept untrusted serialized model state. The namespace is a compatibility key, not access control.

## Use the adapter in another program

1. Check `context_asm::supported(ctx)` before splitting prefill. Use one dedicated context with one sequence and positions starting at zero. Create the cache using a domain covering **all** model parts, execution options, tokenizer, adapters, serialization revision and trust boundary.
2. Call `restore(ctx, cache, ids, count)` once per request. It clears the sequence. A hit directly consumes a borrowed view of the longest saved prefix strictly shorter than the prompt. A cold miss or a rejected engine payload resumes at zero. A rejected payload clears any partially restored state.
3. Process tokens from `hit.tokens` to the chosen boundary. Call `capture` only when the engine holds exactly that prefix. Check `cc_status` after admission. Finish the suffix, request logits and sample. See [the driver](main.cpp) for a working loop.

The sequence API owns the meaning of the bytes. It can represent attention or recurrent state. No extra state-sized vector is needed in the adapter: the engine serializes into core scratch, and restores from a validated RAM slot. The core still copies on admission; the engine may also copy. The cache does not save sampler, RNG, external tool, or speculative execution state.

[Reproduce the CPU checks and see the recorded runs](../benchmarks/cpu-v1/REPORT.md).
