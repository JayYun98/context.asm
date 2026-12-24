# Calibrate ctx-llama prefix prices offline

Use the [CPU chunk32 driver](../../llama-cpp/README.md#price-restores-and-save-intermediate-cuts)
and the full [switch workload](../switch/REPORT.md). The fitter reads
existing JSONL without loading a model. The optional evaluator runs the
actual [prefix planner](../../paged/policy.c) and [cut writer](../../llama-cpp/cuts.hpp)
on different prompts. No runtime reads these estimates automatically.

## Run from the repository root

Python 3.9+ suffices for the tests and offline reports. For collection,
use Linux x86-64 with the pinned Stories15M model and built CPU driver.
Use the same machine, storage, libraries and load for both runs. Pick
a fresh directory under `build/` on that storage.

```sh
python3 -B benchmarks/calibration/test_calibrate.py -v
mkdir build/calibration
export TMPDIR="$PWD/build/calibration"
python3 -B benchmarks/switch/run.py build/calibration/train.jsonl --run build/ctx-llama build/stories.gguf --trials 5
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl --evaluate benchmarks/calibration/coding.trace build/calibration/eval.jsonl --hits 2 --retain 0 --run build/ctx-llama build/stories.gguf
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl --evaluate benchmarks/calibration/coding.trace build/calibration/eval.jsonl --hits 2 --retain 0
```

The last command checks and summarizes the saved pairs offline. Keep both
raw files local. They contain generated text and token IDs. The collector
creates results exclusively. A partial run fails validation.

## Fit one length range per engine

Set an inclusive range before evaluation, for example `--window 100 170`.
Pass the same range to every calibration command. The default covers all
legal prompt lengths for 16 steps. Check `by_prompt_tokens_us` against the
reported evaluation lengths. This training workload only samples a few
lengths. A wider window pools them and can extrapolate.

Use at least five distinct complete ungrouped trials. The binary and model
hashes scope the fit. Switch checks the cuts, tiers and all 16 greedy IDs
against cold. The fitter differences cumulative counters within each worker
and checks payloads, page size, plan arithmetic, timings and persistence.
It rejects missing rates and mixed or shared pages. Grouped saves lack
the one-slot comparison and cannot identify these prices on their own.

| Estimate | Sample in microseconds |
|---|---|
| TOKEN | Off: (TTFT minus lookup) per prompt token, including first greedy selection. |
| RAM, FILE | Priced hits: lookup including reset, planning and deserialization per restored 64 KiB page. Round each payload up. File reads may hit the OS cache. |
| WRITE | Last-cut and one-slot: capture time per rounded page of a single save, including serialization and catalog publication. |

Take each trial's median rate, then the median across trials. Round up to
integer nanoseconds for `--tier-costs RAM FILE TOKEN --admit HITS WRITE RETAIN`.
These effective prices spread fixed overhead across pages. They do not
isolate physical I/O or the marginal cost of eviction. The report splits
write samples by observed eviction and includes both in WRITE. It never
rounds a sum of several cuts as one checkpoint.

Choose HITS and RETAIN **before** looking at the holdout. The example assumes
two future hits and zero additional displacement charge per retained page.
Neither is identifiable from these counters. The planner charges for the
uncached suffix. Admission compares expected savings over the next best cut
with write and retention costs. Inspect `flags` for the exact arguments.

## Use independent coding sessions

[The example](coding.trace) is a hand-written functional workload with a
middle edit, extension, one-offs, cancellation and process restart. It is
not a recorded user trace. For a real evaluation supply a separate JSON
file with `origin` set to `recorded`, a `prompts` map of IDs to single lines
and ordered `workers` arrays of requests. Reuse an ID for the same prompt.
Include at least four completed requests across two prompts. Each worker
reloads the model and opens the preceding worker's store.

Omit `cancel` for a delivered response. Use `before` to skip dispatch or
`late` to discard a fully generated response. Late work counts in generation,
writes, subsequent cache state and wasted time, but not delivered TTFT.
The driver cannot interrupt a running request. This models two endpoints,
not mid-prefill interruption.

Keep related sessions in one split. The tool rejects known switch prefixes,
matching training length and output ID pairs, relabelled example prompts,
duplicate control timings and mismatched input hashes. These checks cannot
authenticate operator provenance or detect all related prompts. If you
tune from this report, reserve another independent evaluation set.

Each trial rotates off, last-cut, fixed switch prices and fitted prices.
Each cached profile starts with its own fresh three-slot store so publication,
eviction and reload can change later hits. Inspect the raw rows for specific
edits, accepted cuts and actual reuse. The report shows:

- Median and range of summed generation and process wall time. Wall includes reload.
- Pooled delivered TTFT p50 and nearest-rank p95, including capture.
- Per-trial medians of reads, writes, publications, evictions, reuse and late work.
- Mean absolute error of fitted plan time against TTFT minus capture per trial.
- Paired generation difference, fitted minus the baseline with lowest median generation.

A negative difference on this workload alone does not justify new defaults.
Check variation, p95, actual hits and eviction counts on representative recorded
sessions. No GPU, device pricing or automatic adoption is covered here.

## Replay a split of recorded sessions

Use one complete `recorded` trace per session in the format above. Keep
worker restarts in that file. Give each session a stable, non-sensitive
ID. Reserve the evaluation sessions before tuning. Keep private inputs
under `build/`. For example, create `build/calibration/split.json` with
paths relative to that manifest. These names stand for your own traces.

```json
{
  "train": {"s1": "s1.trace"},
  "eval": {"s2": "s2.trace", "s3": "s3.trace"}
}
```

Both maps must be nonempty. IDs start with a letter or digit and use
ASCII letters, digits, dots, underscores or hyphens. The preflight checks
all prompts, even requests cancelled before dispatch. It rejects duplicate
JSON keys, repeated IDs regardless of case, example inputs and overlapping
prompt prefixes across sessions. It compares the first 64 characters after
Unicode normalization, case folding and whitespace folding.

```sh
python3 -B benchmarks/calibration/calibrate.py --check-sessions build/calibration/split.json
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl --sessions build/calibration/split.json build/calibration/sessions.jsonl --hits 2 --retain 0 --run build/ctx-llama build/stories.gguf
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl --sessions build/calibration/split.json build/calibration/sessions.jsonl --hits 2 --retain 0
```

Only the switch JSONL fits prices. Use the single-trace command on
`train` sessions to choose HITS and RETAIN, then freeze them. The split
run replays each `train` session once with caching off to check for
matching prompt lengths and greedy IDs across sessions or with switch.
Only `eval` contributes to the comparison. Each session, policy and trial
starts with a fresh store. The last command rechecks the saved controls
and all policy rows against the original split, trace contents, fit and flags.

`comparison.by_session` and `comparison.overall` compare every policy
with `fixed`, chosen before replay. Generation and wall times sum all
trials, including late work. Wall includes reloads. The nearest-rank
`p95_us` pools delivered TTFTs, including capture. `delta` subtracts the
baseline for each of these three metrics. `paired_delta` gives the median
and range of differences computed within each session and trial.

Check the recorded edits, cancellations, reloads and observed evictions
before drawing conclusions. A split cannot prove that sessions are unrelated.
Require lower total time without a p95 regression before changing defaults.

## Stories15M replay after the page changes

The single-trace example ran with Stories15M Q8_0 after the [reopen change](../ordinary-kv/REOPEN.md)
on a Linux x86-64 guest under Rosetta. Five switch trials fit the prices;
five separate example trials per policy gave 40 delivered requests each.
Times in ms. Generation and wall are median sums per trial; p95 pools
delivered requests. Wall includes model reload and store setup.

| Policy | Generation | Delivered TTFT p95 | Worker wall | Reused tokens per trial (median) |
|---|---:|---:|---:|---:|
| Off | 708.949 | 72.655 | 868.092 | 0 |
| Last cut | 589.972 | 65.276 | 925.723 | 256 |
| Fixed prices | 573.775 | 66.743 | 908.006 | 288 |
| Fitted prices | 573.160 | 66.230 | 908.050 | 288 |

Compared with fixed prices, the paired generation difference was −0.067 ms
(median, range −7.626 to +2.140 ms). Both policies had median counts of
nine publications, six evictions and one file hit. The prior run before
the page changes also crossed zero (+2.084 ms, range −35.645 to +50.352 ms
against last cut). The runs were not paired across revisions. This example
does not justify enabling fitted prices by default: last cut had the lowest
p95, and off had the lowest wall time including process restarts.
