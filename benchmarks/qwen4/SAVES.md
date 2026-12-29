# Page fill and durable save overlap on one RTX 4090

Compared with the previous direct build, median summed TTFT fell
**9.7% on switch and 14.3% on coding**. All five complete comparisons
favored the combined build. The worker alone saved 412 and 384 ms on
coding versus fill, but on switch it saved 38 ms, lost 4 ms and saved
54 ms. Keep [worker overlap](../../llm-asm/regions.md#overlap-checkpoint-saves)
opt-in. Page assembly and retention changes apply without the worker.

## Paired timings

Single Vast RTX 4090, 24,564 MiB, driver 610.57.04. As in the
[previous host profile](HOST.md), use Qwen4-35B-A3B UD-IQ4_XS and
llm.asm 27dd4b6 with indexed partial capture, direct restore, FP16 KV,
greedy decoding, 512-token chunks, 4,096 positions and VRAM prefix
reuse disabled. Each trial opens a fresh store, switches among prompts
and restarts its worker. Switch has 12 requests; coding replays nine
requests from [three public histories](PARTIAL.md).

* **runs**: previous direct build, including grouped reads and writes.
* **fill**: same build with page assembly, retention and discard changes.
* **overlap**: fill plus one concurrent checkpoint worker during suffix prefill.

Sum TTFTs within a trial, in ms. Each sum includes the wait for durable
publication. Model loading, warmup, remaining generation, shutdown and
instrumentation are excluded. Rounds run in the orders runs/fill/overlap,
overlap/fill/runs and fill/runs/overlap. Cold controls run once.
The last two columns pool request times within a trace and build; small
samples and a shared host limit conclusions about tail latency.

| Trace / build | R1 | R2 | R3 | Median sum | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Switch / runs | 1,907.89 | 1,926.10 | 1,828.18 | 1,907.89 | 121.61 | 375.04 |
| Switch / fill | 1,732.43 | 1,808.50 | 1,777.84 | 1,777.84 | 112.55 | 364.78 |
| Switch / overlap | 1,694.57 | 1,812.08 | 1,723.73 | 1,723.73 | 121.97 | 359.64 |
| Coding / runs | 3,102.87 | 3,139.00 | — | 3,120.93 | 352.97 | 542.36 |
| Coding / fill | 3,086.07 | 3,060.00 | — | 3,073.03 | 349.08 | 512.81 |
| Coding / overlap | 2,674.23 | 2,675.54 | — | 2,674.89 | 264.87 | 435.95 |

Cold sums were 2,851.89 and 3,920.30 ms respectively. The spot instance
stopped during the last coding round. Of 31 planned trials, 29 completed:
11 audits, 2 cold timings, 15 matched timed trials and one unpaired
coding fill (3,104.84 ms, excluded). Coding medians use rounds 1 and 2
only. In those rounds the six saving requests accounted for 413 and
397 ms of the worker advantage. The three post-restart requests, which
did not save, took about 1 and 13 ms longer than fill.

## Host work and durability

One instrumented pass per trace. MB is decimal. Copies count the
instrumented store and storage objects only. On lookup they include
the independent device audit snapshot; they are not end-to-end memory
traffic measurements. Time figures are summed milliseconds.

| Trace / build | Put copy MB | Lookup copy MB | Discard calls | Put ms | Overlap ms |
|---|---:|---:|---:|---:|---:|
| Switch / runs | 467.87 | 1,899.07 | 6,954 | 426.01 | 0 |
| Switch / fill | 447.12 | 1,846.61 | 183 | 426.51 | 0 |
| Switch / overlap | 447.12 | 1,846.61 | 183 | 457.49 | 108.21 |
| Coding / runs | 617.53 | 1,252.66 | 7,480 | 571.56 | 0 |
| Coding / fill | 586.86 | 1,224.84 | 235 | 547.28 | 0 |
| Coding / overlap | 586.86 | 1,224.84 | 235 | 629.87 | 430.07 |

The worker took longer to finish its own put in both audits. The useful
window depends on suffix length. The five switch saves had 2–94 tokens
left, versus 46–476 for six coding saves. All eleven showed positive
overlap. Summed overlap is not equivalent to TTFT saved. CPU and GPU
activity can contend for host resources; these counters cannot isolate
the cause.

On switch, all three builds wrote 447,406,536 bytes with 5 data and
10 metadata syncs. Coding wrote 587,359,448 bytes with 6 and 12 syncs.
Read and hash byte counts also matched. Files may hit the OS page cache.
All 465 delivered greedy IDs including controls and 69 device readbacks
passed, including a cancellation after the first X token. Reopened
payload digests matched whole saves. Local tests exercised repeated
failed fills, a failed worker append with the old catalog intact, retry
and restart. These are process and I/O fault tests, not power loss tests.

## How saves overlap

The paged store assembles split pages into a candidate frame. A duplicate
returns the frame to the free list. An incomplete fill is discarded on
failure. Restore first protects the resident pages it will keep, then frees
room for missing pages. Adjacent victims share one discard. A previously
resident page needed later in a mixed restore no longer has to be evicted
and copied back to make room for an earlier miss.

For the optional worker, the GPU finishes capturing a checkpoint before
the handoff. The worker runs the same put at the captured cut while the
main thread prefills the remaining tokens. The worker reads the immutable
host buffer and token prefix; the main thread advances the live position.
Only the worker touches the store during the overlap. Its exit wakes the
main thread, which checks completion before the first response. Empty
suffixes and a refused thread creation take the synchronous path.

Both paths use the same data sync, index replacement and directory sync.
An unsuccessful save can still leave inference usable. The API does not
promise to persist every prompt or recover work abandoned before commit.
An audit records the worker's put time and its intersection with suffix
prefill (event 7, nanoseconds; -1 for serial). This is host wall time
overlap, not a CUDA kernel duration. The separate status build reports
the original cut, even when the live position has advanced.

## Reproduce

Use the same [Linux, llm.asm and weight setup](HOST.md#reproduce).
From a checkout containing this report use each commit below in a
disposable tree. The benchmark build injects clocks only into the audit
objects. Do not install the resulting archives.

```bash
set -euo pipefail
repo=$PWD
lab=$(mktemp -d)
for name in full runs fill overlap; do
    case "$name" in
        full|runs) ref=468b75f ;;
        fill) ref=c0716e0 ;;
        overlap) ref=HEAD ;;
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
python3 -B benchmarks/qwen4/host_matrix.py "$lab/bin/mock" "$lab/mock" --saves --mock --agent "$lab/agent.json"
python3 -B benchmarks/qwen4/host_matrix.py "$lab/bin/real" "$lab/real" --saves --model "$MODEL" --ple "$PLE" --gpu 0 --agent "$lab/agent.json"
```

Use fresh result directories. Compare matching rounds, summing
`rows[].ttft_us` per trial and taking the median of those sums. For
per-request p50 and nearest-rank p95, pool the same completed rounds
within each trace and build. For audit accounting use `rows[].host`
and `rows[].overlap_ns`. The overlap benchmark rejects silent serial
fallback on the chosen prompts. See the separate [fixture](../../tests/test_q4_overlap.py)
for serial saves, failed extension and restart.
