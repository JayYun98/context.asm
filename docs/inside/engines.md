# Two engines, two ways to resume a prompt

An early llama.cpp test restored a checkpoint, generated 59 matching tokens and then produced ID **304** where the control produced **322**. The same divergence appeared with the cache disabled. Splitting the original prefill into three batches was enough to change the result.

The core can preserve a buffer perfectly and still leave the engine at the wrong numerical boundary. That is why each adapter decides both what to save and which prefixes it can safely use.

## llm.asm: keep the state that a KV slice would lose

Qwen4 combines attention and recurrent layers. After a prompt chunk, the [Qwen4 adapter](../../llm-asm/context_q4.inc) collects the used attention keys and values, convolution buffers, recurrent state, PLE history and execution position. The model determines the sizes. The core stores the resulting payload as one checkpoint.

The [Linux overlay](../../llm-asm/README.md) restores a complete chunk **strictly before** the prompt ends. The engine evaluates the suffix to reconstruct the final hidden state and logits. On the RTX 4090 with 512-token chunks, the arithmetic was:

```text
31 full chunks × 512 positions = 15,872 restored
16,075 input positions − 15,872 =    203 to evaluate
```

[![The cold worker evaluates all 16,075 tokens. The restarted worker restores 31 chunks and evaluates the last 203.](../assets/qwen4-restart.png)](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/4090-p8/results/native-final.jsonl)

With Qwen4-35B-A3B IQ4_XS, FP16 KV and MTP disabled, the new process matched all 100 greedy IDs. The [test harness](../../benchmarks/qwen4/native_gate.py) also read 391,217,152 bytes back from the GPU for the longest hit. This was a prompt restore. It did not test resuming a random sampler on the GPU.

## llama.cpp: preserve the shape of prefill

The [CPU adapter](../../llama-cpp/checkpoint.cpp) takes a different approach. Its default prompt record holds the entire sequence and the unsampled logits for the next token. A matching prompt can sample immediately. A different ending requires a new prefill, even if most IDs match.

For extensions, `--boundary chunk32` uses 32-token microbatches in both the cached worker and its control. That last condition matters. In the [original failure](../../benchmarks/prompts/REPORT.md#why-exact-prompt-matching-is-the-default), evaluating 186 tokens as 37, 148 and 1 changed the output even without serialization.

## What the timing table measures

The worker processes A, switches to B, then returns to A. These are medians of six rotations on an Apple M5 Pro running Linux x86-64 in Docker with one CPU thread. Off, RAM, File and Restart are milliseconds to the first token **after model loading**. Restart opens a new process. The operating system may satisfy file reads from memory. The final column is tokens per second after the first ID.

| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |
|---|---:|---:|---:|---:|---:|---:|
| Stories15M Q8_0 | 142/142 | 117.08 | 1.74 | 2.33 | 3.69 | 332.74 / 333.45 |
| Mamba 130M F16 | 135/135 | 1,255.15 | 1.52 | 2.29 | 3.99 | 67.32 / 68.63 |
| Qwen3.5 0.8B Q4_K_M | 135/135 | 6,452.28 | 3.55 | 8.61 | 17.06 | 9.80 / 9.44 |
| Qwen3.5 0.8B Q4_K_M, chunk32 | 128/135 | 6,492.11 | 471.90 | 482.39 | 499.95 | 9.83 / 9.75 |

On Qwen3.5 the exact hit skipped all 135 positions. The aligned run still needed seven. The large timing difference is in prefill. Generating all 64 IDs took 12.97 s with the exact cache off and 6.68 s on a RAM hit.

All 38,400 IDs in the timing comparison matched their controls. The separate [pressure test](../../benchmarks/prompts/REPORT.md#checkpoint-churn-and-restarts) matched **1,777,664 generated IDs** across 77 restarts and 10,586 evictions. Recompute the table and count with `make -s test-report`.

## What if the engine owns the pages?

A [vLLM V1 scheduler](../../connectors/README.md#vllm-0110) can skip a whole prompt block only if the worker can load every layer. The connector keeps the verified bytes in the step metadata until the worker copies them into the assigned blocks. Otherwise a cache eviction between scheduling and attention could leave the worker reading unrelated KV. At least one prompt token still runs to produce logits.

[SGLang HiCache](../../connectors/README.md#sglang-056) already stages pages in host memory. Its storage backend receives chained hashes and host offsets. It verifies a page before writing to that offset. A miss leaves the destination untouched. Neither interface carries the sampling history needed for [mid-generation replay](../../llama-cpp/README.md#verify-gpu-resume).

## What a third adapter must decide

Start with a fixed execution profile. Define the domain, the precise position represented by the payload and the conditions for accepting it. Check the position after deserialization. If validation fails, clear any partially restored engine state before running cold.

Then compare a real hit to an uninterrupted control. The [adapter checks](../certification.md) require both reuse and identical outputs. C, [Python and Rust](../paged.md#create-a-branch) clients can access the same storage format. They still need a reader that understands the payload. A llama.cpp sequence cannot be loaded as Qwen4 state just because the outer records have the same version.

---

[Previous: Session management](sessions.md) · [All articles](../README.md#how-it-works) · [Next: Observability and developer tools](observability.md)
