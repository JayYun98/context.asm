# DeepSeek 4.1 Flash 1214 on an RTX 4090

2026-12-20. The replay covers one fixed prompt. See the [full comparison protocol](REPORT.md) for the separate 192-ID test.

## Device and checkpoint transfers

[GPU receipt](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/4090.json). One RTX 4090 with 24,564 MiB, NVIDIA driver 595.99.02, CUDA 12.8.93, Core i9-13900KS, 194,187,886,592 bytes of container RAM and a 500 GiB filesystem. The host reported WD_BLACK SN850X NVMe drives. The container reported `nproc=2` despite a higher nominal CPU quota. We requested 32 threads. Maya logged two for routed CPU experts. The container denied ring setup with `EPERM`. The adapter used native buffered reads. Neither filesystem allocation nor elapsed time measures physical NVMe throughput.

The [CUDA adapter](../../paged/cuda.cu) issued three outstanding uploads and three downloads with a 37-byte final page. The test checked byte equality, a busy shrink, three evictions and allocation release and reattachment under a synthetic reserve. Counters including subsequent reads were 524,325 bytes H2D and 1,572,975 D2H. The inference test below runs a separate CUDA application.

## DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL

The [restricted index](1214-replay.json) pins digests for the seven GGUF headers, dense data, padding and a subset of expert matrices and Engram rows. Its 4,281 ranges cover 23,456,194,621 bytes. The digests came from the [prior diagnostic](DIAGNOSTIC.md), the actual GGUF headers and a padding read. The revision is `d84dcdef7b153330554f89c54070152486b12b8f`. The index refuses reads outside this subset. It cannot verify arbitrary prompts or the complete seven shards.

We prepared 4,053 ranges, 22,426,583,101 bytes. The last two expert layers were left for inference. The live run requested 988,968,960 additional bytes over HTTPS, including 212,244,480 prefetched bytes. It revalidated 21,790,863,421 cached bytes. The next process, without an HTTP origin, revalidated 22,779,832,381 bytes. It made zero HTTP requests.

The driver used the pinned Maya kernels, 150 GB host budget, 4,096 positions, no draft and greedy sampling. Every request used `[0, 19, 13, 19, 31]`. The result was `[20, 201, 20, 13]` in **11/11 requests**, 44 repeated ID positions. No expert reads failed or were skipped. A separate capture wrote 2,733,071 bytes at input position 4. The next process loaded that prefix from file and used the last input ID to recover the logits.

| Process | Requests | TTFT after READY | tok/s |
|---|---:|---:|---:|
| Online, missing ranges | 1 | 20,720.40 ms | 0.291 |
| Offline, first request | 1 | 10,884.40 ms | 0.717 |
| Offline, warm median | 7 | 2,550.91 ms | 1.682 |
| Offline, capture prefix | 1 | 9,745.53 ms | 0.715 |
| Offline, restore prefix | 1 | 2,933.10 ms | 0.590 |

TTFT starts when the worker handles a request, not at process creation. Each rate covers three decode intervals. Warm rates ranged from 1.673 to 1.696 tok/s. The previous diagnostic reported 22.44 tok/s under a different CPU allocation and loader. These short measurements do not isolate either factor. The [full 192-position comparison](REPORT.md) remains separate.

## Reproduce

Run `make test-session-report` to check the [archived GPU receipt](../README.md#verify-the-recorded-runs) without a GPU.

For the GPU check, follow the [range build](../../experimental/deepseek/README.md#optional-http-ranges) in a working directory with `app/`, `maya/` and an unused `ctx/` build directory. Use a fresh local filesystem with sparse files. The next commands download real model ranges. The budgets count requested HTTP data, not disk usage, Git traffic or rental charges.

```sh
make -C app test-tiering test-cuda
CTX_DS41_RANGES=ON bash app/experimental/deepseek/build.sh maya ctx
bash app/experimental/deepseek/test.sh ctx
python3 -B app/benchmarks/deepseek/prime.py cache --budget 24500000000
bash app/benchmarks/deepseek/replay.sh
```

The script writes `results/*.out` and `results/*.log`. An offline miss on another input or an unsupported layout must stop generation. To use other inputs, publish a full digest index using the original weights as described in [the range loader instructions](../../experimental/deepseek/README.md#optional-http-ranges).
