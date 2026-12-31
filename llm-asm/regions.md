# Qwen4 paged region capture

Use [regions.mk](regions.mk) on Linux x86-64 with NASM, GCC, binutils,
Make, Git, patch and Python 3.9+. Run these commands from the repository root.

## Indexed prefix controller

Install the `27dd4b6` pin and test the patched ABI with simulated GPU transfers.
If the installer reports a stale patch, move `llm-asm/build/upstream-prefix`
aside first.

```sh
Q4_PROFILE=prefix sh llm-asm/install.sh /path/to/llm.asm
make paged
make -C llm-asm -f regions.mk test-prefix-regions
```

For the engine, generate a private [prefix domain](README.md#opt-in-to-the-serve_prefix-controller)
for this pin, `prefix.patch`, indexed weights and execution settings.
The paged build derives `prefix.domain` from the same pin tag and
`context.domain` as the v1 prefix build. Use a separate directory for pages.

```sh
make -C llm-asm -f regions.mk Q4_PROFILE=prefix Q4_QSA=1 all
mkdir -m 700 "$PAGED_DIR"
llm-asm/build/regions-prefix-qsa/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
    --serve-abi --no-mtp --context-cache --prefill-chunk 512 3<"$PAGED_DIR"
```

Use the default SM86 engine and two RAM states. The store binds eight
keys on FD 3. Without a valid directory it keeps checkpoints in RAM.
The [indexed profile](README.md#indexed-checkpoints) requires FP16 K/V
and chunks divisible by four. For a separate device readback build, add
`Q4_AUDIT=1`. Run `make -C llm-asm -f regions.mk test-qsa-audit` for the
simulated switch, cancellation, restart and byte checks. Async prefetch is
unavailable in this build. Use the regular Makefile with
`Q4_PROFILE=prefix Q4_PAGED=1 Q4_QSA=1` for whole saves.

## Price host restore and admission

The indexed prefix build above accepts one optional flag with
`--serve-abi` and either `--context-cache` or `--context-host-only`:

```text
--context-costs RAM FILE TOKEN HITS WRITE RETAIN
```

Use unsigned decimal integers up to 4294967295. Choose one time unit for all
prices. RAM and FILE are restore costs per distinct 64 KiB page, including
device transfer. TOKEN is the positive prefill cost per token. HITS estimates
future returns to this checkpoint. WRITE and RETAIN are the one-time costs
per page of capture (including device readback) and keeping space occupied.
These are caller estimates, not measurements or defaults.

On a resident miss the [planner](../docs/tiering.md#choose-a-complete-prefix)
prices each usable cut plus the work to reach the target. A shorter RAM
prefix can beat a longer file prefix. Cold prefill wins ties. The worker
reads only the selected checkpoint and reports the actual hit in READY.

For a new cut the worker estimates a future RAM restore and charges for
every payload page before sharing. It starts a snapshot only when

```text
HITS × (best current cost − pages × RAM) > pages × (WRITE + RETAIN)
```

For example, `--context-costs 1 1 10 1 14 1` skips an eight-token,
five-page cold snapshot: the saving and the cost both equal 75. With two
expected hits the same snapshot qualifies. Zero hits disables new captures,
including repairs, while preserving restores. An existing cut is left alone
unless its selected payload fails validation. A failed restore runs cold,
so a replacement is priced against that cold retry.

Without the flag, the worker chooses the longest match and attempts to
save missing cuts. [Policy tests](../tests/test_q4_prices.py) use simulated
transfers and synthetic prices. Fit prices on your workload before using
them; the tests establish decisions and output parity, not GPU latency.

## Legacy controller

For the `db1c051` pin:

```sh
sh llm-asm/install.sh /path/to/llm.asm
make paged
make -C llm-asm -f regions.mk FIXTURE=1 test-regions all
```

For the engine, generate a private [cache domain](README.md#optional-disk-build),
run `make -C llm-asm -f regions.mk all` and use
`llm-asm/build/regions/qwen35` with the [paged flags](README.md#use-the-page-store).
Use the same domain as an equivalent opaque build. The format is identical.

## What the adapter saves

The ABI loop borrows the matched checkpoint until the next cache operation.
Only a hit validated and restored by the controller can be a parent. The
[adapter](q4_regions.c) checks the saved IDs and compares every previous K/V
row with the new snapshot before appending. On indexed layers it also checks
and appends raw rows and complete four-token pools. It replaces the position, PLE
predecessors, runtime profile, convolution, SSM and PLE history. Cold saves,
changed rows and unsupported plans use a whole checkpoint. If the IDs changed
after restore or the store rejects capture, generation continues without
publishing the child.

The [prefix fixture](../tests/test_q4_region_prefix.py) extends 2,048 tokens
to 2,052 and checks four appends, the complete payload, restart and a rejected
save. The [legacy fixture](../tests/test_q4_regions.py) covers FP16 and FP32.
Both use simulated DMA. The default still transfers every admitted snapshot in full.
The [4090 results](../benchmarks/qwen4/QSA.md) separately check saved
bytes, device state and greedy IDs for the indexed prefix profile. They
include both the host staging comparison and the cost of skipping saves.
MTP and sampled requests bypass the cache.

## Partial device capture

Build with `-f regions.mk Q4_PROFILE=prefix Q4_QSA=1 Q4_PARTIAL=1`.
This creates `build/regions-prefix-qsa-partial/qwen35` under this directory.
See [device results and commands](../benchmarks/qwen4/PARTIAL.md).

Only enable this for the pinned greedy indexed profile with immutable
previous K/V, raw index rows and completed four-token pools. There is
**no comparison of skipped rows**. Re-run the whole-save oracle before
changing kernels, layouts, quantization or alignment. A kernel that rewrites
old rows invalidates this optimization. The default remains the full
readback plus comparison. Non-indexed and new sessions use full capture.

After a validated restore and an admitted extension, each growing region
starts its DMA at `parent_tokens * stride` in both the GPU allocation and
the child's staging layout. Fixed regions still transfer in full. The
header comes from the host. The transfer returns the logical size and
the mode it used. Only the partial put consumes a staging buffer with
holes. It borrows unchanged spans from the parent and rejects ID, profile,
layout or length failures without publishing a whole fallback. The serial
ABI must not perform another cache operation between borrow and capture.
Restore and its independent audit readback always visit every region.

`Q4_STREAM=1` additionally selects an experimental SSE2 store loop for
restore staging (suffix `-partial-stream`). Complete, aligned 64-byte lines
use non-temporal stores and an SFENCE. Short tails and unaligned buffers
use ordinary stores. The store format and DMA call count do not change.

In region audit builds FD 4 kind 6 follows capture time (3) before put time
(4). It sums actual DMA argument lengths for the save only, excluding the
24-byte header, restores and diagnostic reads. Use the matching runner
for old region audit executables without this record.

## Direct host staging

Add `Q4_DIRECT=1` to the indexed partial build above (suffix
`-partial-direct`, incompatible with `Q4_STREAM`). For a fragmented
checkpoint, resolve pages into the private DMA buffer instead of building
a scratch record and copying it again. A contiguous arena hit still needs
one copy. Adjacent file pages can share reads up to 1 MiB, but each page
must pass its original hash check. A failed read may dirty the private
buffer; it returns a miss and supplies no parent to the next save.
The public match and borrow APIs retain their original semantics.

The serial adapter keeps IDs and a header for the next partial put.
Indexed history comes from the existing cache entry. Plain profiles use
the old borrow. Audit builds retain a separate snapshot when needed to
check device bytes after staging is overwritten; use uninstrumented builds
for timings. See [paired host measurements](../benchmarks/qwen4/HOST.md).

Run `make -C llm-asm -f regions.mk Q4_PROFILE=prefix Q4_QSA=1 Q4_PARTIAL=1 Q4_DIRECT=1 test-direct-stage test-qsa-audit`
after the prefix setup and `make paged`.

## Overlap checkpoint saves

Add `Q4_OVERLAP=1` to the direct prefix build (suffix
`-partial-direct-overlap`). This is an opt-in Linux experiment for the
single-owner ABI loop. After capture, a worker saves the checkpoint at
the original cut while the engine prefills the remaining prompt. The
worker owns all store access until it exits. The engine waits for it
before replying, so a new prompt cannot overwrite its inputs. No queued
save outlives the response. Without a suffix or if the operating system
refuses the worker, saving is synchronous.

Set `Q4_OVERLAP_MIN=N` with `Q4_OVERLAP=1` to dispatch only when
at least N prompt tokens remain after the checkpoint cut. For example,
`Q4_OVERLAP_MIN=32` selects serial saves for 0–31 tokens and a worker
from 32 onwards (output suffix `-overlap-min32`). This is a build-time
threshold and a per-request decision. It does not skip a save or change
the publication fence. Omit the minimum to keep the original one-token
rule. Calibration is offline: see the [suffix sweep](../benchmarks/qwen4/SUFFIX.md)
before choosing a value for your host.

Use `Q4_SAVE_STATUS=1` to check admission, binding and persistence errors.
A failed save can still yield a normal inference result. In the separate
audit build, FD 4 kind 7 follows the save result. It reports the time
in nanoseconds common to put and suffix prefill, or -1 for a synchronous
save. See [measurements and commands](../benchmarks/qwen4/SAVES.md).

After prefix setup run:

```sh
make paged
make -C llm-asm -f regions.mk Q4_PROFILE=prefix Q4_QSA=1 Q4_PARTIAL=1 Q4_DIRECT=1 Q4_OVERLAP=1 test-qsa-audit
```
