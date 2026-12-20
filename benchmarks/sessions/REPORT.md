# Generation restart on CPU

2026-12-20. The local test stops while decoding, closes the worker, opens a saved session in another process and generates the remaining IDs. The separate [RTX 4090 run](../deepseek/REPLAY.md) tests CUDA transfers, range-backed weights and a **prompt prefix** restart.

## Local generation

All **7,936 paired IDs matched**, including **3,129 IDs generated after restart**. The short test compares 30 runs of 128 IDs. The long check adds a single run of 4,096. These counts exclude the lifecycle and server tests below.

- Host: Apple M5 Pro, Linux x86-64 in Docker, kernel 6.12.54-linuxkit, no external network. The container had 6 CPUs and 6 GiB. The decoder used one CPU thread. Model loading includes hashing the GGUF. File reads can hit the OS cache.
- Adapter: llama.cpp `4fd791031e645eb8627aeac5fcc720a0826fe276`, CPU, F16 KV, one sequence, deterministic greedy or temperature 0.95 with top-k 40, seed 321 and a 1.08 repetition penalty. Each arm starts with the same text. The first JSON line in each trace records the prompt, GGUF hashes and options. [Binary hashes](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/runtime.sha256).
- Schedule: alternate which arm goes first. A control starts a worker, generates 128 and exits without saving. A split run generates 53, saves, exits, restores in a new worker and generates 75. The final worker also saves. The short window is 512 positions. The long test uses a 4,608-position window and a cut at 3,217. That stress test checks state and IDs, not text quality.
- Throughput: divide the number of intervals after the first remaining ID by elapsed time through the final ID. Both arms use IDs 54 through 128 in the short test. Timing includes per-token pipe and control overhead. Control and split wall times include startup, loading and shutdown. Split time sums both workers, including two saves. It excludes any pause between commands.
- Worker first starts after model load and includes state input, restoration and the next model step. Wall first also includes opening the session and starting and loading the model. Save measures the stop at the cut through publication. Restore measures the worker's state read and sampler recovery. Written is the final save's new page bytes divided by the full logical checkpoint size.

The tables show medians. Parentheses give the minimum and maximum rates. The two runs in each pair can see different CPU loads. Small differences do not establish a throughput gain.

| Model · profile | IDs (resumed) | Control tok/s | Resume tok/s | Worker first ms | Wall first ms | Save ms | Restore ms | Control ms | Split ms | Written % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stories15M-q8_0.gguf · greedy | 640 (375) | 520.54 (482.43–531.40) | 515.30 (471.84–529.50) | 12.72 | 177.52 | 9.32 | 2.24 | 446.73 | 637.65 | 70.27 |
| stories15M-q8_0.gguf · seeded | 640 (375) | 503.28 (393.42–507.76) | 492.05 (485.41–495.42) | 13.91 | 182.80 | 10.56 | 2.56 | 453.19 | 662.20 | 70.27 |
| mamba-130m-hf.F16.gguf · greedy | 640 (375) | 93.44 (63.89–94.84) | 96.47 (86.13–97.04) | 20.68 | 1034.42 | 21.21 | 2.42 | 2531.77 | 3609.98 | 100.00 |
| mamba-130m-hf.F16.gguf · seeded | 640 (375) | 91.33 (81.04–94.57) | 90.45 (87.98–94.09) | 20.80 | 1062.16 | 18.09 | 2.54 | 2577.40 | 3715.24 | 100.00 |
| Qwen3.5-0.8B-Q4_K_M.gguf · greedy | 640 (375) | 12.45 (11.65–13.14) | 12.37 (12.13–13.80) | 97.01 | 2225.57 | 78.09 | 6.38 | 13211.20 | 15147.75 | 96.90 |
| Qwen3.5-0.8B-Q4_K_M.gguf · seeded | 640 (375) | 13.32 (12.14–13.95) | 13.77 (13.04–13.91) | 90.38 | 2173.82 | 71.31 | 6.22 | 12777.68 | 14727.02 | 96.90 |

3,840 matched, including 2,250 resumed.

| Model · profile | IDs (resumed) | Control tok/s | Resume tok/s | Worker first ms | Wall first ms | Save ms | Restore ms | Control ms | Split ms | Written % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stories15M-q8_0.gguf · seeded | 4096 (879) | 187.18 | 189.89 | 19.88 | 229.34 | 79.94 | 6.18 | 15282.90 | 15394.63 | 22.24 |

4,096 matched, including 879 resumed.

## What changed on disk

The first implementation compared pages at fixed offsets. A growing sequence shifted subsequent bytes. The final writer can relocate whole matching pages. We replayed the same cases and checked that the logical SHA-256 after the final save and the generated IDs stayed the same. The two 128-ID profiles are pooled here, ten final saves per model. Save times include engine serialization, the Python pipe and publication. The baseline ran separately, under a different host load. Use the byte counts to assess sharing.

| Case | Fixed-offset new bytes | Final new bytes | Logical bytes | Fixed / final save ms |
|---|---:|---:|---:|---:|
| Stories15M | 1,046,399 | 735,339 | 1,046,399 | 13.85 / 15.35 |
| Mamba | 2,809,820 | 2,809,820 | 2,809,820 | 25.61 / 29.90 |
| Qwen3.5 | 22,019,527 | 21,336,755 | 22,019,527 | 204.52 / 129.84 |
| Stories15M, 4,096 IDs | 28,523,654 | 6,346,654 | 28,540,038 | 257.05 / 132.22 |

The short Stories checkpoint wrote 70.27% of its logical bytes. Mamba wrote 100%. State layout matters. These are native page payloads, not physical SSD bytes. See the [storage contract](../../docs/sessions.md#storage-and-recovery) and the original [short](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/unaligned.jsonl.gz) and [long](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/long-unaligned.jsonl.gz) traces.

## Interrupts and server restart

The [lifecycle checks](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/lifecycle.jsonl) compare independent Stories15M runs. Each compares all 384 IDs. Stop positions depend on process scheduling.

- The live handoff stopped after ID 82 and moved 37 pages to a separate local process. The sender removed the original after acknowledgment. Repeating an identical transfer sent no page bodies. We also exercised the terminal over a PTY. No separate physical SSH host participated.
- Process-group Ctrl+C stopped after ID 21. SIGKILL recovered the last published 19-ID interval. A separate 23 + 41 grammar run matched 64 IDs, and a different GGUF failed to resume.
- With the real [llama-server slot test](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/slot.json), we saved 228,820 bytes, killed the server, started a fresh one and reused all 33 evaluated positions. The 17 + 31 greedy IDs matched the continuous 48. An incompatible configuration failed. This server experiment does not checkpoint the RNG.
- Docker reported `ENOSYS` for `io_uring_setup`. We ran both the [raw ring test](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/ring-vm.log) and [paged store](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/paged-vm.log) with a separate x86-64 Linux 6.12.115 guest. Auto and required ring modes each completed 21 ring reads. Worker mode completed 21 child reads.

## Reproduce

Check the [archived arrays](../README.md#verify-the-recorded-runs), original layout comparison, slot counts and GPU receipt without a model or GPU:

```sh
make test-session-report
```

Build the [pinned adapter](../../llama-cpp/README.md#build). For the [short](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/local.jsonl.gz) and [long](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/long.jsonl.gz) trials use the exact GGUF hashes in each first JSON line. Start with unused output paths. The runner records the current build hashes and refuses to overwrite traces.

```sh
b=benchmarks/sessions
python3 -B "$b/run.py" build/local.jsonl build/stories15M-q8_0.gguf \
  build/mamba-130m-hf.F16.gguf build/Qwen3.5-0.8B-Q4_K_M.gguf
python3 -B "$b/run.py" build/long.jsonl build/stories15M-q8_0.gguf \
  --rounds 1 --steps 4096 --window 4608 --cut 3217 --profile seeded
python3 -B "$b/report.py" build/local.jsonl build/long.jsonl
make test-sessions MODEL=build/stories15M-q8_0.gguf OTHER_MODEL=build/mamba-130m-hf.F16.gguf
make test-slots MODEL=build/stories15M-q8_0.gguf SERVER=build/server/bin/llama-server
```
