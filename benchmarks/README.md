# Benchmark index

Pick the question first. **Restart latency** includes loading a new worker. **Prompt time to first token** starts after the model loads. **Decode rate** measures the intervals after the first token. The reports use different models and workloads.

| Question | Recorded result | Method and data |
|---|---|---|
| What happens when B displaces A on a 4090? | Return TTFT 147.87 ms with resident reuse alone, 51.38 ms with RAM behind it. First saves cost more. | [Qwen4 six modes](qwen4/SWITCH.md) |
| Do indexed appends and selective saves help? | On one 4090 the optimized incremental and whole paths tied. Saving two of five cuts reduced summed TTFT by 13% versus whole in two short trials. | [QSA audits and staging](qwen4/QSA.md) |
| How much work does an ordinary KV append do? | Measure full versus tail inputs, verified reopens and guest I/O against pinned kvpack. | [Ordinary KV driver and limits](ordinary-kv/README.md) |
| Does fitting prices beat fixed prices? | Median paired difference −0.067 ms in the coding example; the range crosses zero. | [Stories15M replay](calibration/README.md#stories15m-replay-after-the-page-changes) |
| Does an earlier cut help after an edit? | 32 extra tokens reused on one edit; 6,400 IDs checked across switches and restarts | [CPU switch trace](switch/REPORT.md) |
| Does a new worker sample the same continuation? | 7,936 matching IDs, including 3,129 after restart | [CPU generation](sessions/REPORT.md#local-generation) |
| How much does a second checkpoint write? | 22.24% of the logical state for the long Stories15M run. Mamba wrote 100% in the short test. | [Page reuse](sessions/REPORT.md#what-changed-on-disk) |
| Can a worker recover after a kill? | The last published generation survived. A separate server slot replay matched 48 IDs. | [Interrupts and server restart](sessions/REPORT.md#interrupts-and-server-restart) |
| Does returning to a prompt skip work? | 38,400 matching IDs over 600 requests with three CPU models | [Prompt replay](prompts/REPORT.md#timed-replays) |
| How much work does SGLang HiCache repeat? | At 16K the probe reads no KV bodies and backup publishes 64 groups instead of 1,024 single pages | [Local CPU measurements](hicache-local/REPORT.md) · [Replay protocol](hicache-local/README.md) |
| Can an arbitrary prefix change the answer? | Yes. One early run diverged at ID 60, even without saving state. | [Regression and boundary policy](prompts/REPORT.md#why-exact-prompt-matching-is-the-default) |
| What happens when RAM fills? | 77 restarts, 10,586 evictions and 1,777,664 matching IDs | [Pressure test](prompts/REPORT.md#checkpoint-churn-and-restarts) |
| How did the original whole-record cache perform? | Earlier CPU baseline with a different state layout | [ABI 1 measurements](cpu-v1/REPORT.md) |

## Verify the recorded runs

Run from the repository root with Git, Make and Python 3.9+. The source tree contains the benchmark programs, their pinned inputs and the reports. The [original measurements](https://github.com/JayYun98/context.asm/tree/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks) live in Git history.

`make benchmark-data` unpacks replay inputs from that revision to `build/recorded/`. The Make targets below do this automatically. Each run verifies the file names and contents against the snapshot. If local inputs differ, move `build/recorded/` aside and rerun `make benchmark-data`. The command never overwrites an existing set of inputs.

A full clone works offline. For a shallow clone, fetch the snapshot once with `git fetch origin ce926a2179e599ab393396ca5730c9d0c860ae46`. For a container without Git, run `make benchmark-data` on the host and copy `build/recorded/` with the source, including its `.revision` file.

Use [`make check`](../CONTRIBUTING.md#choose-a-check) in a checkout to verify all six suites. From a source ZIP alone, `make check-native` exercises the library without the historical data. For individual reports:

```sh
make -s test-session-report
make -s test-report
python3 benchmarks/qwen4/summarize.py
```

The first command checks restart IDs and the restricted GPU replay. The second includes the first, checks the [engine article](../docs/inside/engines.md#what-the-timing-table-measures) against the prompt tables and verifies the stored pressure trace. The third recalculates the Qwen4 comparison below. If you run a Python summarizer on its own, run `make benchmark-data` first. To collect new data, follow the [CPU restart protocol](sessions/REPORT.md#reproduce) or the [prompt protocol](prompts/REPORT.md#reproduce-the-comparison).

## Qwen4 on an RTX 4090

The Qwen4-35B-A3B Ultra weights alone occupied **26.15 GiB** on disk. The test card had **23.99 GiB** of VRAM. Both builds used the [same generation loop](../experimental/qwen4/runner.cpp) and Strata v0.2.30 CUDA kernels. We switched between the [context.asm expert pool](../experimental/qwen4/pool.cpp) and Strata's `ElasticExperts`. Prefix reuse was off in both builds.

| KV format | Input tokens | context.asm (tok/s) | Strata (tok/s) | Decode rate change |
|---|---:|---:|---:|---:|
| INT8 | 1,115 | 128.17 | 120.59 | +6.29% |
| INT8 | 4,075 | 125.52 | 113.66 | +10.43% |
| INT8 | 16,075 | 116.20 | 106.37 | +9.24% |
| FP16 | 1,115 | 110.40 | 102.92 | +7.27% |
| FP16 | 4,075 | 122.17 | 107.17 | +14.00% |
| FP16 | 16,075 | 102.07 | 98.56 | +3.56% |

Each row shows the median of five runs after warmup. Each request generated 100 greedy tokens. Decode timing covered the 99 tokens after the first. **All 4,000 paired token IDs matched** across validation and timed runs.

Each pair ran sequentially on the same RTX 4090. The instance restarted between KV formats and received a different card. See the [full report](qwen4/REPORT.md) for run order, ranges, prefill times, and reproduction steps.

The [first llm.asm experiment](qwen4-baseline/REPORT.md) found an output mismatch. The [corrected run](qwen4/REPORT.md) covers that fix and file prefetch separately. Both reports are in Korean. [Build the Qwen4 runner](../experimental/qwen4/README.md) or [use the llm.asm overlay](../llm-asm/README.md).

## DeepSeek on an RTX 4090

The [DeepSeek 4.1 driver](../experimental/deepseek/README.md) can fetch verified GGUF ranges on demand. On an RTX 4090, we staged 22.43 GB of DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL and fetched another 0.99 GB during inference. Eight offline requests and two prefix checkpoint runs reproduced the online result, `[20, 201, 20, 13]`. The seven warm offline requests had a median of **1.68 tok/s** over just three intervals each. The host exposed two usable CPUs. [Read the limited replay and CUDA results](deepseek/REPLAY.md).

An [earlier diagnostic](deepseek/DIAGNOSTIC.md) compared context.asm, Project Maya and llama.cpp on another host. The [full 192-ID comparison](deepseek/REPORT.md) still needs the complete verified model.

The restricted index covers one fixed input. These runs establish a prompt checkpoint replay. They do not test mid-generation sampler recovery on the GPU. [Read the range loader contract](../experimental/deepseek/README.md#optional-http-ranges).
