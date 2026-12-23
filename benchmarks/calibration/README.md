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
