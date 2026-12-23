# Replay the SGLang HiCache storage path on a CPU

Use this test to isolate per-page work in a single-node, single-request
restore. See the [initial measurements](REPORT.md) and
[page-first follow-up](PLANES.md) for results. No server, model
weights, attention kernels, GPU copies or token sampling run in these
timings. The measured interval ends at the checked host KV buffer.

## Input and timing

[sg_cpu.py](sg_cpu.py) imports the file backend, storage factory and chained
key function from the SGLang 0.5.6 wheel. It compiles selected upstream
methods of `MHATokenToKVPoolHost` and `HiCacheController` without initializing
CUDA streams or distributed workers. It instantiates storage and prefetch
operations from that same source. The script executes Python code from
the supplied wheel; use a trusted, pinned copy.

- One worker process per build, one request in flight across all workers.
  Use TP 1, BF16, `page_first`, 28 layers, four KV heads, 128 values per
  head and 16 tokens per page. The shape follows Qwen2.5-7B. Use a
  synthetic model digest and deterministic random KV bytes, independent
  of the token IDs. This avoids sharing or loading real model state.
- Each token is 56 KiB, each host page 896 KiB. The connector adds a
  32-byte tag, so one record uses 15 native 64 KiB pages before sharing.
  With 1,024 keys and a 4 GiB requested store the effective payload budget
  is 960 MiB. SGLang sends at most 128 host pages per call.
- A prompt uses seed `42/{length}/{trial}`, N+1 token IDs with a repeated
  twelve-ID suffix, and the first N IDs as the reusable prefix. NumPy
  PCG64 uses `[42, N, trial + 1]` for the byte fixture. Each length starts
  with one excluded trial (-1). Each build sees the same data; the
  second build goes first on odd trials. Stores remain open to the
  workload across lengths, including capacity pressure. Connector calls
  acquire and release their own file handles as usual.
- Require a cold miss. Time backup, then clear the target bytes. Time
  prefix lookup (including chained key generation) and transfer. Require
  N saved and restored positions, matching keys and every byte equal.
  `replay_ms` = lookup + transfer, `total_ms` = backup + replay. Generate
  inputs, clear, check equality and initialize the backend outside these
  intervals. The cold lookup is recorded separately. CPU time covers
  worker threads, excluding a separate master. RSS is the worker's
  process high water mark, including PyTorch and the reference buffers.

## Reproduce the pair

Run on Linux x86-64. Use Python 3.12 with NumPy 2.5.5, CPU PyTorch
2.9.1, and the unpacked `sglang/` package from `sglang==0.5.6`. Set
`SG` to that package directory and `SCRATCH` to a private, writable
directory on the filesystem to test. Have several GiB free. The
examples run from the checkout root and create fresh measurement
directories. Keep timing runs serial and use release binaries.

```sh
lab=$(mktemp -d "$SCRATCH/hicache.XXXXXXXX")
mkdir "$lab/base"
git archive cc1c899a0850551c41a2902c00158da09f6495c7 | tar -xf - -C "$lab/base"
make -C "$lab/base" paged
make paged
bench=benchmarks/hicache-local
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
python3 "$bench/replay.py" --sg "$SG" --tmp "$lab" \
    --build "base=$lab/base" --build "candidate=$PWD" \
    --trials 20 > "$lab/ab.jsonl"
python3 "$bench/summarize.py" "$lab/ab.jsonl" --trials 20
```

For the sustained tmpfs run, keep the same two builds. Recreate the
stores at each process start. Run the commands below in order:

```sh
for first in 0 128 256 384; do
    python3 "$bench/replay.py" --sg "$SG" --tmp "$lab" \
        --build "base=$lab/base" --build "candidate=$PWD" \
        --trials 128 --start "$first" > "$lab/wave-$first.jsonl" || exit 1
done
python3 "$bench/summarize.py" "$lab/wave-0.jsonl" "$lab/wave-128.jsonl" \
    "$lab/wave-256.jsonl" "$lab/wave-384.jsonl" --trials 128
```

For the ext4 run, choose an empty scratch directory on that filesystem.
Use starts 0, 20, 40, 60 and 80 with 20 pairs per file. The recorded run
used an ext4 loop device backed by RAM. It measured filesystem overhead
without physical media.

Supply each file in seed order to [summarize.py](summarize.py) with the
number of measured pairs **per file**. It checks sample order, count, bytes, timing
arithmetic and consistent build/runtime identities. Percentiles are
nearest-rank (P95 from 20, P99 from 100 pairs). The median of within-pair
speedups can differ from the ratio of medians. The bootstrap interval
resamples pairs independently and is descriptive; thermal drift and
serial correlation can make it too narrow.

The output includes `comparison` for the whole round trip and
`replay_comparison` for lookup plus transfer. In both, `wins` counts
strictly faster runs of the second build.

Override only one arm with e.g. `--hash-workers candidate=1` or
`--group-pages candidate=1`. Use the same CPU affinity for both. Setting
one page per commit still runs the other changes; a base checkout is
required to measure the entire optimization.

For a full backup that repeats a prefix, add `--reuse 50` or `--reuse 100`
to a context.asm pair. Each measured request keeps the chosen fraction of
the warmup's token IDs and both its K and V bytes. In this mode the initial
lookup (`cold_ms`) must find exactly that prefix. All pages are submitted
for backup again, even when an engine might skip them. The diagnostic
build also checks that only the new suffix causes payload writes.

For the controls use `--lengths 4096 16384 --trials 20`. Keep the normal
two builds for prefix reuse and for separate CPU limits. Prefix the
replay command with `taskset -c 0`, `taskset -c 0-1` or `taskset -c 0-3`.
These limits apply to the workers and the parent process. For
the following three comparisons, use **the candidate directory for both
workers**. Pass their labels to the summarizer as `--before` and `--after`.

| Workers | Extra arguments |
|---|---|
| single, grouped | `--hash-workers single=1 --hash-workers grouped=1 --group-pages single=1` |
| single, candidate | `--group-pages single=1` |
| serial, candidate | `--hash-workers serial=1` |

To test whether the owner thread needs a free core, restrict the entire
process tree to four CPUs with `taskset -c 0-3`. Pass the same release
twice with `--build "three=$PWD" --build "candidate=$PWD"` and add
`--hash-workers three=3`. Use `--before three --after candidate` for
the summary. This is a configuration comparison within the new build.

To compare validation of preloaded records with complete host transfers,
run the following diagnostic in a separate process:

```sh
python3 "$bench/verify_cost.py" --sg "$SG" --tmp "$lab" --build "$PWD" \
    --trials 32 > "$lab/verify-cost.jsonl"
```

It stores one fixture per length, then uses the same page keys for
both operations. The first operation runs the connector's verification
pipeline on immutable records loaded before timing. The second reads
from storage, checks the records and fills the host pool. The script
alternates the order, discards neither arm on a slow trial and checks
every restored byte. Exclude trial -1. The operations overlap different
kinds of work; subtracting their wall times does not measure I/O cost.

For an independent CPU diagnostic, run `python3 "$bench/tag_cpu.py"` with
each Python runtime under comparison. It needs about 1 GiB free. It uses
the standard library, hashing the same 32-byte domain, 32-byte key and
896 KiB input shape as the connector. It does not call the storage library.
The recorded comparison used native ARM64 (A) and translated x86-64 (X)
inside the same VM, in the order A X X A A X X A. Each invocation warms
up and times eight trials with one and four workers in alternating order.
Verify the digest of the entire tag list across processes. Differences
include code generation and library dispatch on each architecture.

## Check errors separately

```sh
make check-native test-connectors
python3 "$bench/compatibility.py" --sg "$SG" --tmp "$lab" \
    --old "$lab/base" --new "$PWD"
PYTHONPATH=bindings/python:connectors python3 "$bench/controller_cases.py" \
    --sg "$SG" --tmp "$lab"
PYTHONPATH=bindings/python python3 "$bench/pressure.py" "$lab" 512
```

- [compatibility.py](compatibility.py) launches old and new readers and
  writers separately. It verifies a full-store replacement and a
  rollback by repacking via `tools/ctx migrate`.
- [controller_cases.py](controller_cases.py) injects bad tags around a
  128-page boundary and lock/clear races. It executes the upstream
  `wait_complete` policy and captures the exact handoff to the host radix
  tree. It does not build a device-side tree or synchronize TP ranks.
- [pressure.py](pressure.py) compares catalog contents, capacity,
  generation, evictions and reopened bytes against an ordered reference model
  under interleaved reads, shared pages and over-budget groups. Each run
  uses 15 scenarios; the last argument selects steps per scenario. Use
  5,000 steps for the report.
- [model_resume.py](model_resume.py) is a secondary correctness check
  with a [built CPU adapter](../../llama-cpp/README.md#build). It
  republishes four real states together, then checks 64 greedy IDs per
  prompt in a fresh process, restored positions and full payloads:

```sh
PYTHONPATH=tools:bindings/python python3 "$bench/model_resume.py" \
    --tmp "$lab" --binary build/ctx-llama --model build/stories15M-q8_0.gguf
PYTHONPATH=tools:bindings/python python3 "$bench/model_resume.py" \
    --tmp "$lab" --binary build/ctx-llama --model build/Qwen3.5-0.8B-Q4_K_M.gguf
```

Use the model paths on your machine. If using a copied runtime, set
`LD_LIBRARY_PATH` for these commands to the directory containing its
matching shared libraries.

## Attribute work

Use a **separate** checkout or scratch copy for the diagnostic builds.
The optional [trace header](trace.h) counts requested bytes and calls
from the native store and storage translation units, including page
hashes, mappings and syncs. It requires the single-owner test process.
Use an absolute path to this header and force a rebuild of those objects
for each side. For example, in a disposable Linux copy `$copy`:

```sh
make -C "$copy" -B -f Makefile -f - TRACE="$PWD/$bench/trace.h" paged <<'FLAGS'
build/paged-store.o: PAGED_FLAGS += -include $(TRACE) -DHICACHE_DEFINE_TRACE
build/paged-storage.o: PAGED_FLAGS += -include $(TRACE)
FLAGS
python3 "$bench/replay.py" --sg "$SG" --tmp "$lab" --build "trace=$copy" \
    --profile --trials 1 > "$lab/diagnostics.jsonl"
```

[replay.py](replay.py) adds per-phase open/commit counters, native
metrics, process I/O and cProfile output. The thread CPU sum for tag
checks is separate from owner-thread cProfile samples. Neither the
instrumented elapsed times nor these overlapping counters are valid
as release performance numbers.

## Reference backends

Replace the first `--build` with `--build file`, `--build nixl`, or
`--build mooncake`. In the summary set `--before` to the same name.
Use the pinned SGLang File and NIXL POSIX generic APIs and the v1 API
for Mooncake. File clears its temporary directory outside the measured
interval. NIXL and Mooncake retain data until their worker exits.

NIXL used `nixl-cu12==0.8.0` with the POSIX plugin and its CUDA
runtime libraries discoverable by the dynamic loader. Raise the soft
descriptor limit for this worker (e.g. `ulimit -Sn 65536`). Mooncake
used `mooncake-transfer-engine==0.3.7.post2` and `requests`. Supply the
matching `--mooncake-master /path/to/mooncake_master` if it is not on
PATH. The harness starts a temporary master on loopback, connects with
TCP and a 12 GiB RAM segment, and terminates that master on exit.
Use short fresh runs to fit available memory and avoid old keys. Never
point these tests at a live store. The backends do not offer identical
durability, integrity checks, capacity or eviction semantics.

The comparison uses five runs of four pairs with starts 0, 4, 8, 12 and
16. For each start run the first three lengths together with
`--lengths 1024 4096 8192`. Start new processes for `--lengths 16384`.
Keep the context.asm build second. Pass each set of lengths separately
to the summarizer with `--trials 4`.

For the separate File control, use `--empty-store --build file` and
`--build "candidate=$PWD"` with 20 pairs in one run. Both workers use
a new private directory and backend on each trial. Directory creation,
backend setup and cleanup happen outside the timers. Keep these results
separate from trials that reuse a directory.
