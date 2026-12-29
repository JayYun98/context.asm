# Host staging and page I/O on one RTX 4090

Summed TTFT fell **11.1% on switch and 7.8% on coding** against the
existing partial build in the one complete round. The largest switch
difference was removing the intermediate copy (185 ms); the subsequent
read grouping saved 8 ms on switch and 58 ms on coding. The page store
groups writes without changing its format. Direct restore and grouped
reads require [Q4_DIRECT=1](../../llm-asm/regions.md#direct-host-staging).

## Timings without profiling

One paired round in fixed order (base, batch, direct, runs) per trace;
12 switch requests and 9 coding requests. Values in ms. Nearest-rank
p95 equals the maximum at these sample sizes. TTFT includes synchronous
saves but excludes model load, warmup and subsequent generation.
The rental ended after both first rounds to stay below the spending
limit; the second and third rounds are missing. Do not infer production
tails or separate host variance from treatment effects here.

| Trace / build | Sum TTFT | p50 | p95 |
|---|---:|---:|---:|
| Switch / cold | 3131.52 | 270.86 | 462.07 |
| Switch / base | 2305.12 | 174.03 | 403.90 |
| Switch / batch | 2241.75 | 169.79 | 393.45 |
| Switch / direct | 2056.80 | 130.59 | 398.99 |
| Switch / runs | 2048.63 | 128.28 | 396.60 |
| Coding / cold | 4135.75 | 447.46 | 654.18 |
| Coding / base | 3605.94 | 374.70 | 617.25 |
| Coding / batch | 3494.50 | 370.55 | 624.70 |
| Coding / direct | 3381.58 | 371.17 | 567.51 |
| Coding / runs | 3323.23 | 369.32 | 564.98 |

## Host profile

Each row is **one separate audit**, not a TTFT sample. Counts are calls;
times are summed milliseconds. Read and write cover pread and pwrite
(including index writes); sync sums fdatasync and fsync. Copy and hash
here count **puts only** in the two instrumented storage objects.
Match and put are outer host calls including instrumentation and other
work. Do not add the columns.

| Trace / build | Reads | Writes | Read | Write | Sync | Copy | Hash | Match | Put |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Switch / base | 8861 | 6827 | 153.6 | 80.6 | 131.9 | 202.6 | 34.3 | 710.5 | 474.4 |
| Switch / batch | 8861 | 10 | 160.6 | 354.4 | 151.6 | 208.1 | 33.4 | 761.4 | 774.6 |
| Switch / direct | 8861 | 10 | 105.7 | 252.2 | 128.4 | 207.8 | 32.7 | 736.4 | 643.7 |
| Switch / runs | 734 | 10 | 91.1 | 59.4 | 138.2 | 206.6 | 33.2 | 713.1 | 460.3 |
| Coding / base | 8060 | 8961 | 141.2 | 108.1 | 628.2 | 265.4 | 43.8 | 574.6 | 1089.1 |
| Coding / batch | 8060 | 12 | 137.9 | 149.6 | 161.4 | 269.4 | 43.2 | 573.5 | 665.4 |
| Coding / direct | 8060 | 12 | 71.5 | 150.0 | 180.0 | 264.6 | 44.9 | 567.7 | 679.9 |
| Coding / runs | 602 | 12 | 57.4 | 129.0 | 164.5 | 262.8 | 44.5 | 551.2 | 640.4 |

* On switch each variant read 580,518,032 and wrote 447,406,536 bytes.
  Coding read 528,089,184 and wrote 587,359,448 bytes. Data and metadata
  sync counts stayed at 5 + 10 and 6 + 12. File reads may hit the OS
  cache. Fewer syscalls did not guarantee faster writes: identical write
  grouping took 59–354 ms on switch. The 628 ms coding baseline sync
  time makes attributing the drop in put time to batching alone unsafe.
* Direct staging removes the second payload pass for fragmented restores.
  All restore payloads totalled 1,019,772,928 and 663,683,072 bytes
  excluding headers. These are logical DMA bytes, not measured DRAM
  traffic. The audit keeps a snapshot for the independent device check.
  Storage copy counters include this snapshot but exclude the old
  adapter copy loop. Compare uninstrumented times for the net effect.
* The remaining put copy cost (203–269 ms) warrants profiling page
  retention and allocation separately. Repeat with randomized order
  and controlled storage before changing defaults. Keep the data
  barrier before catalog publication.

## Controls

One Vast RTX 4090 (24,564 MiB, driver 610.57.04). Same
[QSA setup](QSA.md) and [public coding histories](PARTIAL.md):
llm.asm 27dd4b6, Qwen4-35B-A3B UD-IQ4_XS, FP16, greedy, MTP off,
4,096 positions, chunks of 512. VRAM prefix reuse disabled.
The four builds all use partial capture. Base = 89dca4a; batch adds
contiguous writes (06c5a41); direct also stages into the private host
buffer with single-page reads; runs also groups reads up to 1 MiB.

Separate cold controls and whole-save oracles checked token pieces,
greedy IDs, reopened payloads and device readbacks. The switch cancel
audit stops X after one token. Across 13 audits including controls,
549 IDs and 84 restored device states passed. Capture DMA stayed at
439,910,400 and 578,813,952 bytes. Timed builds check pieces and hits.
Both weight hashes and all ten rebuilt engine hashes matched.

## Reproduce

On x86-64 Linux, follow [the pinned weight instructions](QSA.md)
and install the [patched prefix source](../../llm-asm/regions.md#indexed-prefix-controller)
in the current checkout. Use a path without spaces. The script below
uses fresh **disposable** trees because the audit variant replaces two
objects in the paged library. Do not link that archive into another client.

```bash
set -euo pipefail
repo=$PWD
lab=$(mktemp -d)
for name in full base batch direct runs; do
    case "$name" in
        full|base) ref=89dca4a ;;
        batch) ref=06c5a41 ;;
        *) ref=HEAD ;;
    esac
    mkdir "$lab/$name"
    git archive "$ref" | tar -x -C "$lab/$name"
    mkdir -p "$lab/$name/llm-asm/build"
    cp -R llm-asm/build/upstream-prefix "$lab/$name/llm-asm/build/"
    (cd "$lab/$name" && bash "$repo/benchmarks/qwen4/host_build.sh" "$name" "$lab")
done
make paged
python3 -B benchmarks/calibration/agent_replay.py --fetch
python3 -B benchmarks/qwen4/agent_inputs.py >"$lab/agent.json"
export PYTHONPATH="$repo/bindings/python" TMPDIR="$lab"
python3 -B benchmarks/qwen4/host_matrix.py "$lab/bin/mock" "$lab/mock" --mock --agent "$lab/agent.json"
python3 -B benchmarks/qwen4/host_matrix.py "$lab/bin/real" "$lab/real" --model "$MODEL" --ple "$PLE" --gpu 0 --agent "$lab/agent.json"
```

The matrix plans 39 JSON files including controls. Each uses a fresh
store with two workers. Time only the numbered rounds 01–03; take
the sum of `rows[].ttft_us` per trace and round. Sum the audit counters
in `rows[].host.match_ns` and `rows[].host.put_ns` separately.
