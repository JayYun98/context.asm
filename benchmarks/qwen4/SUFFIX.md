# When to overlap durable checkpoint saves

**No fixed-cut GPU crossover has been established.** The earlier RTX 4090
traces show a loss at 2 remaining tokens, mixed results at 6, and wins at
all observed lengths from 46 onward. Start by testing 46 as a conservative
candidate, not a portable default. The default build still saves serially;
the existing overlap build still uses a worker from one token.

## What the previous GPU traces say

These are the [27 paired saving requests](#paired-requests) from
[SAVES.md](SAVES.md), **before** the frame reuse change. Pair the same
trace, trial and one-based request in fill and overlap. Check tokens,
hits and output pieces against the audit; exclude hits without saves and
unpaired trials. Save 1 denotes a whole capture and 2 an append. For these
requests the suffix is `1 + (tokens - 1) % 512`. Positive gain means lower
TTFT with a worker. Values are medians of paired differences.

| Remaining tokens | Gain (ms) | Worker wins |
| ---: | ---: | ---: |
| 2 | −5.69 | 0/3 |
| 6 | +0.97 | 4/6 |
| 46 | +44.17 | 2/2 |
| 94 | +27.27 | 6/6 |
| 187 | +59.80 | 2/2 |
| 248 | +68.58 | 2/2 |
| 338 | +71.97 | 2/2 |
| 461 | +84.21 | 2/2 |
| 476 | +76.38 | 2/2 |

Six tokens is the first positive sample median, but those six requests
lost 2.884 ms in total. No data between 6 and 46; payload sizes,
restores, trace and save type vary. Selecting the recorded worker time
only from 46 tokens would save 971.916 ms versus serial over 8,470.868 ms
of saving requests, compared with 946.152 ms for always using the worker.
That 25.764 ms difference is an in-sample estimate, not a run of this
policy. It does not account for different cache histories.

## Current validation

The Linux fixture uses the patched ABI, real storage, a byte tokenizer
and simulated device memory. It checks the actual route at all observed
lengths, the threshold edges, rejection under a file-size limit,
unchanged catalog after failure, retry and restored output after restart.
The 28-save store regression compares identical 14,676,480-byte writes:
338 → 28 data writes, 299 → 20 hole punches, 640 → 20 RAM discards;
28 data and 56 metadata syncs in both. These are syscall counts, not
GPU latency measurements.

The new RTX 3090 spot attempt stopped during weight staging. No inference
samples were collected. Run the sweep below before recommending a
threshold for the new store.

## Protocol

The [previous run](SAVES.md) mixed save sizes, suffix lengths and hits.
Here every miss saves the same 512-token cut (78,282,776 bytes including
the header). Change only the suffix bucket and the three-digit key in a
synthetic list prompt. Check the actual tokenizer count. Use two greedy
pieces, FP16 KV, no MTP, 4,096 positions, host-only prefix reuse, the
indexed Qwen4-35B-A3B UD-IQ4_XS profile and the llm.asm 27dd4b6 overlay.
This is a short prefill experiment, below the sparse selection boundary.
It does not measure an agent session, a cold SSD read or a long append.

Each binary gets a fresh directory, one worker and an untimed warmup.
Rotate and reverse bucket order; every key in a sweep is new. Include
the transition from an empty eight-slot store to repeated eviction.
The final request repeats the third-last key to force a 512-token
restore. Exclude warmup and that restore from all latency comparisons.
TTFT runs from ABI submission through the first piece, including save
completion. The process startup, separate audit and reopen checks are
outside this interval.

* **prior**: serial on e6f128a, before frame reuse changed.
* **fill**: serial with ascending frame reuse and adjacent RAM discard.
* **overlap**: same store, worker for every nonempty suffix.
* **adaptive**: same store, worker at or above the calibrated minimum.
  Both routes save; this is separate from deciding whether to save.

Train on keys 100–129 (fill then overlap). For each candidate cutoff,
sum the median paired TTFT gains in buckets at or above it, weighting
each bucket equally. Maximize this sum, breaking ties toward the higher
threshold. Include 513 for always serial. Freeze the threshold before
keys 200–249 (overlap, adaptive, fill, then prior after the audits).
The batches run sequentially on a shared host. Differences in clocks,
storage queueing and process order can affect the result. Five samples
per bucket cannot establish a tail-latency bound.

## Reproduce

Follow [the pinned Linux, model and prefix setup](HOST.md#reproduce).
From this revision, use clean directories per binary; profiling replaces
the local store objects. Run the fixture before renting a device.

```bash
set -euo pipefail
repo=$PWD
lab=$(mktemp -d)
for name in full prior fill overlap min{1,2,4,8,16,32,64,128,256,512,513}; do
    ref=HEAD
    case "$name" in full|prior) ref=e6f128a ;; esac
    mkdir "$lab/$name"
    git archive "$ref" | tar -x -C "$lab/$name"
    # Use the same byte tokenizer and 512-token fixture cut for all versions.
    cp llm-asm/mock.asm "$lab/$name/llm-asm/"
    mkdir -p "$lab/$name/llm-asm/build"
    cp -R llm-asm/build/upstream-prefix "$lab/$name/llm-asm/build/"
    (cd "$lab/$name" && bash "$repo/benchmarks/qwen4/host_build.sh" "$name" "$lab")
done
make paged
export PYTHONPATH="$repo/bindings/python" TMPDIR="$lab"
python3 -B benchmarks/qwen4/suffix.py "$lab/bin/mock" "$lab/mock" --mock
python3 -B benchmarks/qwen4/suffix_replay.py "$lab/mock"
python3 -B benchmarks/qwen4/suffix.py "$lab/bin/real" "$lab/real" --model "$MODEL" --ple "$PLE" --gpu 0
python3 -B benchmarks/qwen4/suffix_replay.py "$lab/real"
```

## Paired requests

```csv
trace,trial,request,tokens,restored,save,suffix,serial_us,worker_us
switch,1,1,2054,0,1,6,361409,355582
switch,2,1,2054,0,1,6,364778,381677
switch,3,1,2054,0,1,6,367174,359638
switch,1,2,606,0,1,94,175433,147749
switch,2,2,606,0,1,94,180089,146194
switch,3,2,606,0,1,94,179107,152255
switch,1,3,2566,2048,2,6,163510,162859
switch,2,3,2566,2048,2,6,170030,168751
switch,3,3,2566,2048,2,6,166479,167757
switch,1,4,606,0,1,94,171977,148168
switch,2,4,606,0,1,94,175524,155175
switch,3,4,606,0,1,94,178383,149286
switch,1,5,3586,2560,2,2,236630,242315
switch,2,5,3586,2560,2,2,241949,255159
switch,3,5,3586,2560,2,2,240999,244984
coding,1,1,1723,0,1,187,491287,424397
coding,2,1,1723,0,1,187,484162,431453
coding,1,2,1485,0,1,461,348882,267973
coding,2,2,1485,0,1,461,349284,261768
coding,1,3,1272,0,1,248,321663,257195
coding,2,3,1272,0,1,248,321372,248683
coding,1,4,3118,1536,2,46,440041,389869
coding,2,4,3118,1536,2,46,435771,397612
coding,1,5,3036,1024,2,476,512811,435947
coding,2,5,3036,1024,2,476,511468,435563
coding,1,6,2386,1024,2,338,439990,366512
coding,2,6,2386,1024,2,338,440666,370195
```
