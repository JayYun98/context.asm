# Switching between prompts on one RTX 4090

**For an immediate repeat, keep the native path.** For A after an unrelated B,
adding two RAM slots cut median time to the first token from 147.87 to
51.38 ms. It also made the first A 42.34 ms slower. A file recovered evicted
prompts and survived restart, but writing it on every miss raised tail latency.

## What ran

One RTX 4090 (24,564 MiB, driver 580.196.07), pinned llm.asm
`27dd4b655f5f3fd95bd1eb1e91c1fb80377e65b3`, Qwen4-35B-A3B UD-IQ4_XS,
[GGUF pair and hashes](fetch.sh), FP16 KV, greedy, no MTP, 512-token
chunks, max sequence 4,096. The first attempt with the default controller
gave zero hits even on repeats. These weights include an indexer. The
runner rejected the trace. **All results below use the same opt-in indexed
controller**, including the old-core control.

[Trace](../../tests/qwen4_switch.py): one short warmup per worker, then
A A B A B C D A, restart with the same private directory, then A X. X is A
plus a suffix. At 270 word groups A had 1,086 tokens, X 1,089. Each response
had eight generated pieces. RAM had two slots, files eight. The file paths
can use the OS page cache. No claim about physical SSD speed.

## Six modes after both optimizations

Milliseconds from BEGIN to first TOKEN **after model load**, including
save-on-miss. Each position and each ten-request sum is the median of three
trials. p50 and nearest-rank p95 pool all 30 requests per mode; the mix
matters. “Return” is request 4; “evicted” is request 8; X follows the
restart A, so it can hit RAM even without a file.

| Mode | First A | A again | Return | Evicted | Restart A | X | p50 | p95 | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Off | 155.35 | 147.37 | 147.52 | 147.53 | 153.94 | 146.37 | 148.19 | 156.13 | 1491.30 |
| VRAM | 155.22 | 0.80 | 147.87 | 147.80 | 156.22 | 146.64 | 148.60 | 156.35 | 1347.88 |
| RAM | 197.86 | 51.26 | 49.12 | 163.09 | 198.80 | 50.38 | 162.15 | 198.84 | 1276.91 |
| RAM + file | 287.58 | 51.04 | 49.31 | 88.42 | 126.32 | 49.71 | 108.44 | 287.58 | 1370.70 |
| VRAM + RAM | 197.56 | 0.80 | 51.38 | 162.93 | 194.71 | 50.49 | 162.09 | 198.82 | 1226.10 |
| All three | 248.19 | 0.80 | 51.37 | 88.71 | 124.72 | 49.59 | 106.89 | 248.19 | 1282.27 |

Both worker lifetimes include startup, warmup, decode and exit. Medians of
the sums differ much less than TTFT. Host high-water marks are the largest
observed per-worker VmHWM, including weights. VRAM is device-wide. Busy
seconds integrate sampled utilization across the whole interval at ~200 ms.
They can alias short kernels and vary even for identical controls. Do **not**
interpret them as kernel time or measured compute savings.

| Mode | Two workers, s | Peak host MiB | Sampled peak VRAM MiB | Estimated busy s |
|---|---:|---:|---:|---:|
| Off | 9.310 | 19872 | 20770 | 2.57 |
| VRAM | 9.199 | 19842 | 20834 | 2.81 |
| RAM | 9.228 | 20166 | 20770 | 3.55 |
| RAM + file | 9.314 | 20281 | 20770 | 2.99 |
| VRAM + RAM | 9.170 | 20164 | 20834 | 2.11 |
| All three | 9.265 | 20197 | 20834 | 2.70 |

## Why the first request was expensive

The initial v1 put copied the payload to scratch, scanned it for the v1
checksum and copied the record into a slot. First use faulted in both
buffers. After size validation a plain external put can write directly
into its slot. Captures with fallible callbacks, inputs in the arena and the
page backend still stage. For even ID counts and at least 4 KiB of payload,
the final variant also copies and updates the same checksum in one pass.
A file hit uses the slot returned by installation without rescanning RAM.

Three trials per variant. The first two variants alternated order on the same
host. The last ran later on that host, so the last step is not a randomized
paired comparison. No statistical significance claim. Put times come from
**one instrumented run** per build, not the timed trials.

| Core | First RAM put ms | First file-backed put ms | RAM first TTFT ms | VRAM + RAM sum ms | All three sum ms | All three evicted ms |
|---|---:|---:|---:|---:|---:|---:|
| Staged (`98e4e7f` core) | 72.04 | 172.36 | 235.59 | 1335.37 | 1334.93 | 69.09 |
| Direct slot | 41.80 | 103.16 | 203.72 | 1254.43 | 1333.31 | 88.58 |
| Direct + fused copy | 34.50 | 90.77 | 197.86 | 1226.10 | 1282.27 | 88.71 |

The final all-tier trace ranged from 1,252 to 1,327 ms. Its first capture
took 7.35 ms, the return after B spent 6.51 ms in match and 7.28 ms in
device restore. File lookup and verification after eviction took 43.69 ms
versus 24.23 ms before; after restart the corresponding values were 77.28
and 76.69 ms. The RAM-only return spent 4.50 ms in match.

Two CPU probes on the same host used an 83.1 MiB synthetic payload
(the earlier non-indexed size, not the indexed device span).
[host_put.py](host_put.py) checked equal portable record hashes. Across
eight alternating pairs, first put fell from 66.40 to 38.09 ms and minor
faults from 42,548 to 21,274. In ten more pairs the fused copy reduced a
repeat put from 12.07 to 7.89 ms. [file_faults.py](file_faults.py) put three
keys in two RAM slots and checked two consecutive file hits. In forward
then reverse build order the old first read took 23.96–23.99 ms (zero new
minor faults), the fused one 42.63–44.80 ms (21,273). All second reads
took 22.90–23.59 ms with zero faults. The first eviction now pays the
scratch allocation previously charged to the first save.

## What was verified

The 540 timed requests agreed on READY and output pieces with the cold
control. A second executable collected 2,400 numeric IDs on 300 requests,
including control requests, with no differences. It poisoned the host
transfer buffer, read each restored GPU region back, and compared against
the saved slot before suffix execution on all 90 host restores. This is
a transfer check, not a comparison against every intermediate cold tensor.
Native VRAM hits skip host restoration; the audit checks their outputs.

| Word groups | A / X tokens | Host cut | Device bytes checked per restore |
|---|---|---:|---:|
| 270 | 1086 / 1089 | 1024 | 90,406,912 |
| 511 | 2050 / 2053 | 2048 | 114,655,232 |
| 640 | 2566 / 2569 | 2560 | 126,779,392 |

At 511 groups the suffix crosses the 2,052 sparse threshold. The 640
group cut is already beyond it. Both longer cases were audit only, on
the final build. Ten attention indexers add 3,200 bytes per token to
the [older layout](REPORT.md): 256 raw plus 64 pooled bytes per layer
per token at aligned cuts. Device bytes exclude the 24-byte adapter header,
token IDs and record envelope. This experiment does not cover sampled
generation, MTP, other model geometries, long coding sessions or pricing
policies. Files use the v1 record store, not paged incremental capture.

## Reproduce

Use Linux x86-64 and a disposable checkout of the [prefix pin](../../llm-asm/README.md#opt-in-to-the-serve_prefix-controller).
Set MODEL and PLE to the two GGUF files from the `get main.gguf` and
`get ple.gguf` lines in fetch.sh. Verify both hashes. Set GPU to the engine's
device index. Prepare a private 32-byte domain for these weights, engine,
patch, core and settings following the [adapter guide](../../llm-asm/README.md).
Do not reuse a cache directory from another profile. With two slots:

```sh
make build/context.o
make -C llm-asm Q4_PROFILE=prefix Q4_DISK=1 Q4_QSA=1 test all
make -C llm-asm Q4_PROFILE=prefix Q4_DISK=1 Q4_QSA=1 Q4_AUDIT=1 test all
bin=llm-asm/build/prefix-disk-2-qsa
mkdir build/switch
for groups in 270 511 640; do
  python3 -B tests/qwen4_switch.py "$bin-audit/qwen35" "$MODEL" "$PLE" \
    --gpu "$GPU" --paired --label candidate --audit --steps 8 --groups "$groups" \
    >> build/switch/runs.jsonl || exit 1
done
python3 -B tests/qwen4_switch.py "$bin/qwen35" "$MODEL" "$PLE" \
  --gpu "$GPU" --paired --label candidate --steps 8 --trials 3 >> build/switch/runs.jsonl
python3 -B benchmarks/qwen4/switch_summary.py build/switch/runs.jsonl
```

Start with a fresh output directory. The command runs the control first,
reverses other modes on odd trials, and checks each trial before printing.
For telemetry, collect UTC `nvidia-smi` samples on the same host for the
single assigned device throughout the runs with
`--query-gpu=timestamp,memory.used,utilization.gpu,power.draw --format=csv,noheader,nounits --loop-ms=200`
in a sibling `monitor.csv`. Provide multiple JSONL paths with distinct
build labels to compare outputs across builds. To isolate the host path,
build `make build/libcontext.so` in each tree, then pass both paths to
`python3 -B benchmarks/qwen4/host_put.py` and
`python3 -B benchmarks/qwen4/file_faults.py`. The latter uses a temporary
directory on the current filesystem.
