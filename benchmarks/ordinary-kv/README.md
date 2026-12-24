# Ordinary KV comparison

[Driver](ordinary.rs) · [Paired runs](run.py) · [Coverage and summaries](report.py)

Both libraries receive the same deterministic token IDs and token-major U8
matrix. This measures persistence and recovery of ordinary KV bytes, not
model execution. A fresh working directory and key belong to just one case.
Use a scratch filesystem with several GiB free. The large cases also need
several GiB of RAM. Start with `--sizes 4 --catalog 1 16 --trials 1`.

The baseline below predates two optimizations. See the paired trials for
[puts and live restore](COPY.md) and [file restore after restart](REOPEN.md).

## Build and run

Use Linux x86-64, Python 3.9+, NASM, GNU make, a C compiler, Git and Cargo
(Rust 1.89 used here). Set KV_SRC to a clone containing
[kvpack a045208](https://github.com/High-Performance-AI-Lab/kvpack/tree/a0452082617e4bdecf5f94c9f53aa43611fb59e0).
Set SCRATCH to a local directory. From the context.asm root, build the
driver in a disposable export. Both libraries link into the same executable.
Use a fresh tree for each revision so Cargo relinks the external archive.

```sh
set -eu
make paged
pin=a0452082617e4bdecf5f94c9f53aa43611fb59e0
tree=$(mktemp -d "$PWD/build/kvpack-XXXXXXXX")
git -C "$KV_SRC" archive --output="$tree/src.tar" "$pin"
tar -C "$tree" -xf "$tree/src.tar"
mkdir -p "$tree/crates/kvpack/src/bin"
cp benchmarks/ordinary-kv/ordinary.rs "$tree/crates/kvpack/src/bin/"
cargo rustc --manifest-path "$tree/Cargo.toml" --release --locked -p kvpack \
  --bin ordinary -- -C link-arg="$PWD/build/libcontext-paged.a"
bin="$tree/target/release/ordinary"
bench=benchmarks/ordinary-kv
python3 -B "$bench/run.py" "$bin" "$tree/one.jsonl" --root "$SCRATCH" --single-cut --catalog
python3 -B "$bench/report.py" "$tree/one.jsonl" --single-cut --catalog
python3 -B "$bench/run.py" "$bin" "$tree/wide.jsonl" --root "$SCRATCH" --trials 1
python3 -B "$bench/report.py" "$tree/wide.jsonl" --trials 1
```

Use the same case flags on both commands. Output files must be new. Use
`--baseline-context /path/to/another/ordinary` on both to compare two
context.asm builds. Each run alternates the order of the two sides by
case and trial. An incomplete or duplicate matrix, a bad phase, or a
different number of published cuts fails validation.

## Verify reopen read volume

To check each worker instead of relying on median MiB, add
`--verify-reads` to the **report** command. For example:

```sh
python3 -B "$bench/run.py" "$bin" "$tree/reads.jsonl" --root "$SCRATCH" \
  --sizes 4 --percent 0 --catalog --trials 1
python3 -B "$bench/report.py" "$tree/reads.jsonl" --verify-reads \
  --sizes 4 --percent 0 --catalog --trials 1
```

The check uses the Linux worker's `/proc/self/io` **read_bytes** delta
around `reopen` alone. It excludes store open, other workers and catalog
queries. Every warm worker must report zero and every advised worker
must report at least the **final** payload size, including for appends.
One failed or unavailable observation gives exit status 1. Per-trial
results go to stderr; stdout keeps the usual table. Older JSONL works:
the report recomputes evidence from the raw counters.

| JSONL `read_evidence` | Observed worker read volume |
|---|---|
| `zero` | No reads charged; consistent with a page cache hit |
| `partial` | Positive but less than the logical payload |
| `at_least_payload` | At least as many bytes as the logical payload |
| `unavailable` | Missing, unreadable or decreasing counter; JSON `null` |

The advised row records `advice` separately: `requested`, `unsupported`
or `no_files` (older runs: `unknown` in the report). Even a successful
request does not establish eviction. Worker counters can include metadata
and readahead. They cannot identify which pages were read or whether a
host cache served a guest request. **No outcome proves physical NVMe I/O.**

Run `python3 -B benchmarks/ordinary-kv/test_reads.py -v` for a small
file round trip with separate Python workers and report boundary tests.
It needs neither linked store and makes no assumption about eviction.

## What the numbers mean

- Default: 8 KiB per token. kvpack production v1 publishes every 256
  tokens and the final cut. context.asm publishes one per call. At
  128/512/1024 MiB these are 64/256/512 vs one. `--single-cut` controls
  this difference: 256 rows of 512 KiB, 2 MiB or 4 MiB. Such wide rows
  are synthetic. Neither shape represents a serving engine.
- A full write publishes the whole state. An append first publishes a
  parent, then extends it by 1%, 10% or 50% of the **final** tokens,
  rounding up (3, 26, 128 of 256). This is not a random edit.
  context.asm uses `cc_capture_regions` with the tail; kvpack's public
  ExportSession sees all bytes again. Similar disk traffic can still
  mean very different CPU work. The report separates parent from append.
- The [paged store](../../docs/paged.md) uses 64 KiB pages, two keys and
  space for two full states in RAM and storage. It checks every admission,
  publication status, match length and actual serving tier. kvpack uses
  LocalStore, raw codec, exact qualified writes, a verified restore sink
  and four restore workers. `kvpack-plain` disables optional encryption for
  these fresh synthetic stores; authentication stays enabled. Use
  `--store kvpack` for encryption. This is not a comparison of equivalent
  protection, retention policies or crash guarantees.
- Live restore follows the write. For context.asm the driver requires RAM;
  kvpack builds and runs a restore plan. Warm and advised reopen each use
  a new process. Only the latter attempts fsync and POSIX_FADV_DONTNEED
  on this case's files. Store open is timed separately. All checks use
  a prefilled output buffer and compare every byte after the timed call.
- Each operation records elapsed time, process CPU and changes in
  `/proc/self/io`. Peak RSS is the **whole worker's** VmHWM (Linux
  ru_maxrss fallback) including input and output, not library memory.
  The report gives time median and range, CPU and I/O medians, and the
  largest peak. An I/O median is `NA` if any contributing value is null.
- The catalog case holds 1, 16, 256 or 1,024 one-token records. After
  reopening and verifying the last payload, it times 128 exact metadata
  queries. A size check and authenticated candidate resolution have
  different contracts. Use the within-store trends only.

## Recorded baseline

Apple M5 Pro, six-vCPU Lima VM with 10 GiB RAM, Ubuntu 24.04.4, Linux
x86-64 under Rosetta. The guest disk is virtual. Results describe these
configurations only. Some other tests ran during the last large trial.
The first cohort used context.asm `98e4e7f` and the pin above.
All 216 single-cut worker records passed (3 trials per side, size,
append percentage and phase). Below: median [min, max] ms for a full
state, excluding open. These measurements precede the [paged copy optimizations](COPY.md).

| MiB | Store | Full write | Live restore | Warm reopen | Advised reopen |
|---:|---|---:|---:|---:|---:|
|128|context.asm|271 [175,435]|66 [65,70]|110 [108,115]|123 [121,126]|
|128|kvpack-plain|774 [770,785]|186 [183,186]|193 [192,193]|198 [197,201]|
|512|context.asm|826 [661,996]|260 [250,261]|423 [411,423]|481 [472,483]|
|512|kvpack-plain|2967 [2930,2992]|655 [653,656]|668 [664,674]|685 [684,688]|
|1024|context.asm|1901 [1777,1996]|545 [542,624]|870 [855,900]|975 [973,1003]|
|1024|kvpack-plain|6024 [5996,6207]|1280 [1280,1298]|1292 [1287,1356]|1350 [1332,1450]|

For 1 GiB the warm restore read zero bytes from the guest block layer
on both sides. After the hint, restore read 1,024 and 1,026 MiB. The
largest write-worker peaks were 4,103 vs 2,189 MiB. At a 10% append,
the stores wrote 104.48 vs 104.81 MiB, but spent 77 vs 2,735 ms of
process CPU. This comparison charges the full second public export to
kvpack; it does not isolate delta encoding speed.

The 8 KiB run passed 88 worker records (one trial). At 1/16/256/1,024
records, 128 metadata checks took 0.012/0.015/0.038/0.161 ms in
context.asm and 14.395/13.997/14.747/15.732 ms in kvpack-plain.
A separate 128 MiB encrypted full export, live check and two reopens
passed. An encrypted 4 MiB second export with an overlapping cut returned
an immutable-target error in this harness. No encrypted append timing is
reported. The driver propagates rejection instead of retrying as plaintext.
