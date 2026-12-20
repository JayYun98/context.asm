# context.asm

**Pause an LLM mid-sentence. Resume at the next token in a new process.**

```text
Process 1   … Lily asked her                       saved after token 53
Process 2                   mom, "Mommy, why …     resumed at token 54
```

We stopped Stories15M after `her`. The next worker sampled ` mom` (token ID 16823) and another 74 tokens. **All 128 IDs matched** an uninterrupted run.

**context.asm** is a local checkpoint library for LLM inference on Linux x86-64. Link the NASM core through its C ABI or use the included llama.cpp CPU adapter. The adapter saves model state, token history and sampler state in a directory. No cache server is required.

[Run the example](examples/README.md) · [Embed the library](docs/cache.md#save-and-restore-a-prefix) · [Documentation](docs/README.md) · [Benchmarks](benchmarks/README.md) · [Compare approaches](docs/README.md#where-contextasm-fits)

## Try it with llama.cpp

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

**No model handy?** Check the recorded token IDs with Make and Python 3.9+:

```sh
git clone https://github.com/JayYun98/context.asm.git
cd context.asm
make -s test-session-report
```

Look for `3,840 matched, including 2,250 resumed` and `4,096 matched, including 879 resumed`. This checks saved traces offline. To run the native cache with synthetic state, [try the four-token demo](examples/README.md#try-the-cache-without-a-model).

## What survives a restart?

| Your task | What gets saved | Entry point |
|---|---|---|
| Continue sampled output | Sequence state, pending token, RNG state and history for grammar and repetition rules | [Named sessions](docs/sessions.md) |
| Reuse a prompt | Evaluated prompt and next-token logits, or an aligned prefix | [Prompt cache](llama-cpp/README.md#keep-the-prefill-shape-reproducible) |
| Restart a local server | One idle slot with its evaluated prefix. The next request supplies its own sampler. | [llama-server](docs/sessions.md#save-a-llama-server-slot) |
| Integrate another engine | Token IDs and the bytes your engine exports, including recurrent or convolution state | [C ABI](context.h) and [page store](docs/paged.md) |

Keep the model, runtime and execution settings fixed. A checkpoint contains private inference state. It does not include the weights, the surrounding application or a larger context window. [Compatibility and limits](docs/README.md#compatibility)

## Does resuming change the output?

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

## How much prefill can a prompt hit skip?

When a user switches from prompt A to B and back to A, the engine can restore A before sampling. On Qwen3.5, a RAM hit cut time to the first token from **6,452 ms to 3.55 ms**. Generating all 64 tokens took 6.68 s instead of 12.97 s. Decode stayed near 10 tokens/s.

These are medians from six rotations on the same CPU setup. Off, RAM, File and Restart measure milliseconds to the first token **after model load**. Restart opens a new process. The OS can cache file reads. The last column measures tokens per second after the first token.

| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |
|---|---:|---:|---:|---:|---:|---:|
| Stories15M Q8_0 | 142/142 | 117.08 | 1.74 | 2.33 | 3.69 | 332.74 / 333.45 |
| Mamba 130M F16 | 135/135 | 1,255.15 | 1.52 | 2.29 | 3.99 | 67.32 / 68.63 |
| Qwen3.5 0.8B Q4_K_M | 135/135 | 6,452.28 | 3.55 | 8.61 | 17.06 | 9.80 / 9.44 |
| Qwen3.5 0.8B Q4_K_M, chunk32 | 128/135 | 6,492.11 | 471.90 | 482.39 | 499.95 | 9.83 / 9.75 |

All 38,400 IDs in this comparison matched their controls. A separate [pressure test](benchmarks/p21-p28/REPORT.md#checkpoint-churn-and-restarts) matched **1,777,664 generated IDs** across 77 restarts and 10,586 evictions. [Why exact prompts are the default](benchmarks/p21-p28/REPORT.md#why-exact-prompt-matching-is-the-default)

## Build your own adapter

Run `make` for the NASM library, or `make paged` for shared pages, prefetch and device transfers. Both use Linux syscalls and link without libc. The optional page store adds a C11 build step. The CLI and model adapters have their own dependencies.

- [C, Python and Rust](docs/README.md#embed-the-library) · [GPU, RAM and file budgets](docs/tiering.md)
- [Qwen4 on llm.asm](llm-asm/README.md) · [RTX 4090 comparison with Strata](benchmarks/README.md#qwen4-on-an-rtx-4090) · [DeepSeek range loading](benchmarks/README.md#deepseek-on-an-rtx-4090)
- [Report an issue](https://github.com/JayYun98/context.asm/issues) · [Contribute or run the tests](CONTRIBUTING.md) · [Source notices](docs/README.md#source-notices)
