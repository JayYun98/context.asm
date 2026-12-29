# QSA checkpoints across a switch and restart

For partial readback and coding histories, see the [follow-up experiment](PARTIAL.md).

Compare the pinned Qwen4 engine with host checkpoints only. This isolates
the page store from VRAM prefix caching. Use the [prefix setup](../../llm-asm/regions.md),
the [pinned pair](fetch.sh) and an isolated checkpoint domain. The runner
opens a new store per trial; the second worker reopens the first worker's
files. Warmup, model loading, offline inspection and audit are outside TTFT.

| Mode | Save rule | Expected committed cuts |
|---|---|---|
| cold | Cache off | None |
| full | Whole on a missing cut | A, B, X, C, Y |
| regions | Append verified K/V and both QSA planes, replace fixed state | A, B, X, C, Y |
| policy | Same region adapter, prices `12 30 100 1 50 5` | A and Y |

The first process runs A B X C Y B A C Y. The second runs Y B X.
A, X and Y are extensions of the same text at cuts 2,048, 2,560 and 3,584.
B and C have unrelated 512-token cuts. With explicit prices the 512-token
extension to X does not pay for a new save. Y then starts at A, not X.
The prices deliberately exercise this trade-off; they are not fitted.

## Two RTX 4090 spot runs

Both hosts exposed one GeForce RTX 4090 (24,564 MiB, driver 610.57.04).
We used llm.asm `27dd4b6`, Qwen4-35B-A3B UD-IQ4_XS, FP16 KV, 512-token
prefill chunks, 4,096 positions, greedy, MTP off and four generated IDs per
request. The page store had room for two maximum-size payloads in RAM and
eight keys on disk. File hits may be served from the OS cache. The 200 ms
device samples do not measure kernel time or peak allocations.

For the test inputs the tokenizer produced A=2,054, X=2,566, Y=3,586 and
B=C=606 tokens. An initial 511-group prompt placed the answer suffix too
early: X restored zero. We discarded this attempt, switched A to 512
groups and reran every control. The cuts and hit checks stayed the same.

The table shows the **sum of 12 request TTFTs**, in milliseconds. This
includes synchronous saves and the recompute after skipped saves. It
excludes loading both workers, warmups, decode after the first token and
the separate audit. Compare within a column. The order for host 1 was
whole, scalar, vector, policy, then the reverse. Spot interruption left
three timings from the second round available locally. A dash means no
recovered measurement.

| Host 1 mode | Round 1 | Round 2 | Page file MiB |
|---|---:|---:|---:|
| Cache off (one control) | 2,752.80 | — | 0 |
| Whole | 2,097.90 | — | 426.35 |
| Regions, scalar history check | 2,370.03 | 2,585.82 | 426.35 |
| Regions, vector history check | 2,357.16 | 2,413.91 | 426.35 |
| Vector + selective | 1,938.50 | 2,039.14 | 212.16 |

Selective saves reduced summed TTFT by 17.8% and 15.5% versus vector
history checks alone. Per-round p95 rose from 366.83 to 371.29 ms and
374.49 to 375.33 ms. Here nearest-rank p95 of 12 requests is the maximum.
These two short runs do not estimate a production tail. The scalar to
vector change saved 28.68 and 82.96 ms on X and Y together. Whole saves
were still faster than either form of unconditional incremental capture
in the one complete comparison. Both use the same content-indexed page
store: the file allocation was identical. MiB above is `st_blocks * 512`
for `ctx.pages`, not bytes written to a drive.

### Host 2: effect of the staging fix

The first round ran the vector check, then the same binary configuration
with the local copy bound, then the new adapter with prices, then whole.
We recovered a second whole → selective pair before the time limit. We
did not combine latency samples across hosts.

| Mode | Sum TTFT ms | p50 ms | p95 ms | First Y after restart ms | Second sum ms |
|---|---:|---:|---:|---:|---:|
| Cache off | 2,920.67 | 253.22 | 431.94 | 431.94 | — |
| Whole | 2,086.40 | 153.19 | 384.16 | 201.87 | 2,084.44 |
| Vector, old copy | 2,320.06 | 172.76 | 380.05 | 229.62 | — |
| Vector, new copy | 2,085.54 | 151.62 | 387.31 | 197.48 | — |
| New copy + selective | 1,807.19 | 104.71 | 381.99 | 199.98 | 1,809.20 |

The staging fix reduced summed TTFT 10.1% in one comparison; the maximum
increased 7.26 ms. Its 0.86 ms difference from whole is too small to call
a win. Selective capture saved 279 and 275 ms versus whole. Including all
four decode tokens, summed request times in round one were 2,590 ms for
the old copy, 2,355 ms for the new copy and 2,076 ms with admission.
Including both process launches and warmups, worker wall times were
11.04, 12.08 and 10.45 seconds respectively. This is not evidence of
faster model loading.

Keep pricing opt-in. These scripted extensions favor skipping short-lived
cuts, and the long-tail sample is small. Refit and test on independent
session traces before changing defaults.

## Where the time went

On the first 4090, nine restores in the region audit spent 1,229 ms in
lookup and staging, 46 ms in the restore transfers. Five captures took
25 ms to read the device and 540 ms to commit. The equivalent whole-save
run spent 796 ms on lookup and staging. These are sums from one
instrumented process pair, not times to subtract from the clean runs.

In `q4_region_match`, GCC reloaded the length from `parent.hit` for every
stored byte. A byte pointer can alias that field. Keeping the bound in
a local constant produced a vector loop with a scalar tail. The staging
buffer is still separate from the page store and the borrowed parent stays
valid. No GPU allocation or page format changed.

[Staging probe](staging.py) on the second RTX 4090. Each row is the median
of 12 pairs in alternating order, discarding one warmup pair per cut.
The old and new adapters share the store, pinned destination and GPU.
All 48 pairs favored the new host loop. All 96 readbacks matched.

| Cut | Old lookup + stage ms | New ms | Old host → GPU ms | New ms |
|---:|---:|---:|---:|---:|
| 512 | 43.753 | 6.186 | 3.104 | 3.104 |
| 2,048 | 74.420 | 20.737 | 4.514 | 4.460 |
| 2,560 | 83.198 | 23.154 | 4.931 | 4.927 |
| 3,584 | 98.449 | 26.585 | 5.984 | 5.979 |

This uses synthetic data with 66,158,592 fixed bytes, 23,680 per token and
a 24-byte header. It exercises the real page store, two indexed appends
and exact lookups. The CUDA driver copies a single span including the
header. The engine instead issues a transfer per region. This probe
isolates the host loop; it does not predict TTFT.

## What the audits check

The [runner](../../tests/qsa_switch.py) starts a new worker for the second
phase. It requires the full hit vector, including the 3,584-token file
hit on the first request after restart:

- Always save: 0, 0, 2048, 0, 2560, 512, 2048, 512, 3584 / 3584, 512, 2560.
- Selective: 0, 0, 2048, 0, 2048, 0, 2048, 0, 3584 / 3584, 0, 2048.

The whole-save audit committed five full states. In both region builds,
X and Y committed as appends. With the policy, A was whole and Y was
incremental. On each restore the audit poisons the host payload, reads all
device regions back and compares them byte for byte with the selected
checkpoint. The region adapter uses the original borrowed parent for this
comparison. A second cache lookup would end the borrow.

After closing the workers, reopen the page store and compare the SHA-256
of each payload with the whole-save reference keyed by the saved token IDs.
Compare the returned token pieces with a separate cache-off worker. Audit
builds additionally compare the numerical token IDs. The cancellation
control interrupts X after its first token and checks all subsequent
requests against the uninterrupted run. This checks recovery after a
client cancellation, not resumption of a sampled stream or a process crash.

Each host supplied 42 verified restores (4,839,768,064 device bytes) and
237 audited non-control IDs equal to the corresponding cold IDs. The five
whole-checkpoint hashes also matched across the two hosts. Sampled device
memory reached 20,756 MiB on both. Each host produced its own cancellation
audit. Only completed, recovered trials are counted: 14 on host 1 and 13
on host 2 including all controls and audits.

## Reproduce

Use the [indexed setup](../../llm-asm/regions.md#indexed-prefix-controller)
and a private cache domain per execution profile. Run `make paged` first.
Build the whole and region adapters with and without FD 4 instrumentation:

```sh
for a in 0 1; do
    make -C llm-asm Q4_PROFILE=prefix Q4_PAGED=1 Q4_QSA=1 Q4_AUDIT="$a" all
    make -C llm-asm -f regions.mk Q4_PROFILE=prefix Q4_QSA=1 Q4_AUDIT="$a" all
done
export PYTHONPATH="$PWD/bindings/python"
work=$(mktemp -d "$PWD/build/qsa.XXXXXXXX")
export TMPDIR="$work"
full=llm-asm/build/prefix-paged-2-qsa
regions=llm-asm/build/regions-prefix-qsa
trial() {
    python3 -B tests/qsa_switch.py --model "$MODEL" --ple "$PLE" --gpu 0 "$@"
}
trial "$full-audit/qwen35" cold --audit > "$work/cold-audit.json"
trial "$full-audit/qwen35" full --audit --control "$work/cold-audit.json" > "$work/full-audit.json"
for mode in regions policy; do
    trial "$regions-audit/qwen35" "$mode" --audit --control "$work/cold-audit.json" \
        --whole "$work/full-audit.json" > "$work/$mode-audit.json"
done
trial "$regions-audit/qwen35" regions --audit --cancel --control "$work/cold-audit.json" \
    --whole "$work/full-audit.json" > "$work/cancel.json"
trial "$full/qwen35" cold > "$work/cold.json"
trial "$full/qwen35" full --control "$work/cold.json" > "$work/full.json"
for mode in regions policy; do
    trial "$regions/qwen35" "$mode" --control "$work/cold.json" > "$work/$mode.json"
done
```

For the original scalar comparison build the region executable from
`7fba53e`, for vector comparison with the old copy use `f4d5c92`, and
for the new copy use `120f2ea`. Use the corrected [runner](../../tests/qsa_switch.py)
from `f4d5c92` or later for every binary. Host 1 used the vector build at
`010fdd4`, with the same adapter as `f4d5c92`. Run each command in its own
output file. Compute the sum over `rows[].ttft_us` and divide by 1,000.
For p50 use the median; p95 is the 12th sorted value in this trace.

For the staging comparison, use the same x86-64 Linux compiler for the two
adapters. Run from a Git checkout containing the measured revisions.
Use a host with a free CUDA device 0, its driver library and enough RAM
for the store, the generated source and the two transfer buffers. Omit
`--cuda` for a CPU-only smoke test.

```sh
make paged
work=$(mktemp -d "$PWD/build/stage.XXXXXXXX")
for rev in f4d5c92 120f2ea; do
    git show "$rev:llm-asm/q4_regions.c" > "$work/$rev.c"
    gcc -D_GNU_SOURCE -I. -std=c11 -O3 -Wall -Wextra -Werror \
        -ffreestanding -fno-stack-protector -fno-builtin -shared -fPIC \
        "$work/$rev.c" -o "$work/$rev.so"
done
python3 benchmarks/qwen4/staging.py build/libcontext-paged.so.1 \
    "$work/f4d5c92.so" "$work/120f2ea.so" --cuda --pairs 12 > "$work/pairs.jsonl"
```

Each JSONL row contains one measured sample. Group by `cut` and `after`
and take the median of `stage_ns` or `h2d_ns`. Within a cut, compare
equal `pair` numbers. The two adapters see the same page store. Only the
new adapter constructs the synthetic snapshots, so this does not measure
the relative cost of saving them.
