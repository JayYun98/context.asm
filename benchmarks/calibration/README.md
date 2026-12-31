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

### Read the placement and admission decision

Only `--sessions` reports `comparison.promotion`. The same command checks
saved JSONL without `--run`. Each held-out session and trial contributes
one pair to `pairs`. The candidate is always `fitted` and the baseline is
always `fixed`. The report sets `eligible` to true only if all three checks pass:

| Check | Reason if it fails |
|---|---|
| Summed `generation_us` drops strictly, including discarded work. | `generation_not_lower` |
| Pooled delivered TTFT `p95_us` stays equal or drops. | `p95_regression` |
| Both policies use the same cache budget throughout the split. | `unverified_memory` |

Read the timing differences in `comparison.overall.fitted.delta`. Worker
wall time and the median of paired differences are diagnostics. Check
`reused_tokens_delta` in the decision for the change in total reuse
(fitted minus fixed). A gain in reuse cannot offset a p95 regression.

The verified flags give both policies three slots. Each cache row must
report the same positive RAM and storage limits in whole pages, with no
device memory. Usage can differ within those limits. `limits` reports the
effective byte limits from the driver, which cover cache pages only.
Missing or inconsistent budget evidence leaves `limits` null and blocks
promotion. Invalid pairs, controls or provenance still abort the report.

Check the recorded edits, cancellations, reloads and observed evictions
before drawing conclusions. A split cannot prove that sessions are unrelated.
The decision applies to this split only. It never changes runtime defaults.

## Prepare public coding agent histories

Run these commands from the repository root. The first command downloads six
public JSON files with curl. Omit `--fetch` to regenerate offline. The converter
checks each SHA-256 before parsing, treats commands as text, and prints only
the manifest path. Keep raw histories and derived prompts under ignored
`build/agent-replay/`. Copy the whole `replay/` directory for a split run.

```sh
python3 -B benchmarks/calibration/agent_replay.py --fetch
python3 -B benchmarks/calibration/calibrate.py --check-sessions build/agent-replay/replay/split.json
python3 -B benchmarks/calibration/test_agent_replay.py -v
```

Use the switch fit from above. Give each run a fresh results path.
Omit `--run` and its two arguments to verify the saved rows offline.

```sh
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl --sessions build/agent-replay/replay/split.json build/agent-replay/sessions.jsonl --hits 2 --retain 0 --run build/ctx-llama build/stories.gguf
python3 -B benchmarks/calibration/calibrate.py build/calibration/train.jsonl --evaluate build/agent-replay/stress.trace build/agent-replay/stress.jsonl --hits 2 --retain 0 --run build/ctx-llama build/stories.gguf
```

### Source and split

The [SWE-bench Verified submission](https://github.com/SWE-bench/experiments/blob/40f164d5b8f1d249bf95a6df8b74b577fd8e519d/evaluation/verified/20250726_mini-v1.0.0_gpt-4.1-2025-04-14/metadata.yaml)
identifies mini-SWE-agent v1.0.0 with GPT-4.1 dated 2025-04-14.
Its public `assets.trajs` points to the S3 `bash-only` prefix.
[agent_replay.py](agent_replay.py) pins the URL, instance IDs and raw
SHA-256 digests. The S3 objects can change independently of Git.
Each key ends in `trajs/<instance>/<instance>.traj.json`. The local
`raw/` directory stores the original bytes by filename.

Take the first trajectory key in each of the first six project directories
in lexicographic order, without filtering by outcome. Reserve Astropy for
train. Hold out Django, Matplotlib, Seaborn, Flask and Requests. Each
repository contributes one issue. All share the agent, model and benchmark.
This small split tests reuse across successive requests within each project.
Only switch fits prices. Freeze policy settings before either evaluation.

### What a recorded request preserves

Use one worker per trajectory. Reconstruct the inputs immediately before
the first six assistant responses in `messages`. Start with the first 220
UTF-8 bytes inside the initial user's `<pr_description>`. For each subsequent
request append ` $ COMMAND > OUTPUT` to its predecessor. Take up to 23 bytes
each from the preceding assistant's first fenced bash block and the following
user's `<output>`. Fold whitespace before clipping, discard partial UTF-8
characters and trim trailing whitespace in each excerpt. An empty output
contributes no output text. The separators are literal text.

The 36 prompts are printable ASCII, 220 to 479 bytes. The construction caps
each at 480 bytes, leaving room for Stories15M tokenization and special tokens
within the 497 input tokens allowed for 16 steps. Each extension preserves
the previous text. Tokenization at the join, 32-token cuts and admission
determine actual reuse. Check `reused_tokens` and the raw rows.

`recorded` describes the source and order. These are lossy projections.
They omit shared instructions, reasoning, most code and output, later turns,
timing and provider formatting. The driver generates 16 new greedy IDs per
request. Only recorded history feeds later requests. This measures cache
behavior on short text, not task success or original serving performance.

### Synthetic pressure and reload

`stress.trace` has origin `synthetic`. Use it only with `--evaluate`.
Neither map in `replay/split.json` includes it. It shares evaluation inputs,
so it supplies no independent holdout.

1. Send Django request 3. Cancel request 4 before dispatch. Send request 5.
2. Branch at request 3 with a different command in place of the original
   continuation. Discard this response after generation and cache updates.
3. Reopen the store in a new worker and retry that branch.
4. Send request 5 from each of the other four held-out repositories. These
   compete for three slots. Revisit Django request 5 and extend to request 6.

Each trial has 11 events, 10 generations and 9 delivered responses. The
branch, interleaving, cancellations and reload are invented. Inspect
evictions and hits by policy. Admission can skip writes, so slot pressure
alone does not prove displacement.

### Measured on Stories15M Q8_0

**Keep fixed prices as the control.** The fitted plan reduced generation
time by 38.4% versus off, but reused exactly as many tokens as fixed prices.
Against fixed, the 68 ms total generation difference over 150 requests came
with a 1.747 ms higher pooled p95. Across the 25 paired session trials the
generation differences ranged from −76.900 to +30.921 ms (median −1.622 ms).
Three of five projects had a higher p95. This misses the adoption criterion.

Linux x86-64 under Rosetta on Apple silicon, local guest filesystem.
Five switch trials yielded RAM/file/token/write prices of
17,643/42,118/749,129/486,500 ns in the units above. Astropy was excluded
from scoring. We froze HITS=2 and RETAIN=0 before evaluating the other
five repositories with six projected requests each, five repeats per policy.
The table sums generation and worker wall (including load) across those
25 sessions. TTFT p95 pools the 150 responses; all greedy IDs matched off.

| Policy | Generation s | Worker wall s | p95 ms | Reused tokens | Evictions |
|---|---:|---:|---:|---:|---:|
| Off | 16.294 | 18.494 | 115.701 | 0 | 0 |
| Last cut | 10.275 | 14.961 | 57.418 | 9,760 | 35 |
| Fixed | 10.097 | 14.771 | 55.377 | 9,760 | 35 |
| Fitted | 10.029 | 14.686 | 57.124 | 9,760 | 35 |

**Separate synthetic stress.** Over five trials the median generation times
were 1,214.180/944.576/953.015/984.783 ms in the same order. Pooled p95
for the 45 delivered responses was 118.845/106.308/102.001/104.017 ms.
The three cache policies each reused 416 tokens and had one file hit per
trial at the median. Last cut evicted five entries versus eleven with either
price policy. The fitted run spent a median 35.888 ms on discarded work.
These are short CPU projections, not full agent tasks or GPU estimates.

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
