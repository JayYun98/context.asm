# Optional llm.asm Qwen4 overlay

From the context.asm root, prepare a disposable copy on the host. The installer reads Git objects from the sibling checkout or the path passed as its first argument. It pins `db1c05124aa4dfb250560f8518cd8adb46e703fe`. Move `llm-asm/build/upstream` aside to regenerate it after changing the patch.

```sh
sh llm-asm/install.sh
```

Build the core first. Run the following commands on Linux x86-64 with GNU make, NASM, binutils and Python 3 for tests. The binaries link statically without libc.

```sh
make build/context.o
make -C llm-asm test all
llm-asm/build/ram/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
    --serve-abi --no-mtp --context-cache --prefill-chunk 64
```

Use the native ABI v1 pipes with temperature zero. Omit `--context-cache` for a cold baseline. The adapter targets the pinned Linux SM86 engine, Qwen4 with dim 2048 and HC width 8192, 1 to 64 validated trunk layers, and FP16 or FP32 KV. Other models, MTP, sampling, incompatible geometry and allocation failures use cold prefill. Chat, other backends and bare metal do not use the adapter.

## Opt in to the SERVE_PREFIX controller

Set `Q4_PROFILE=prefix` for installation and builds. This profile pins `27dd4b655f5f3fd95bd1eb1e91c1fb80377e65b3` in `llm-asm/build/upstream-prefix`. The default profile still uses `db1c051`.

```sh
Q4_PROFILE=prefix sh llm-asm/install.sh /path/to/llm.asm
make build/context.o
make -C llm-asm Q4_PROFILE=prefix test all test-disk
llm-asm/build/prefix-ram-2/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
    --serve-abi --no-mtp --context-cache --prefill-chunk 64
```

Omit `--context-cache` for cold prefill. With caching enabled, the upstream controller tries its VRAM leaf and parent first. An exact hit can report the entire prompt in READY. On a miss it drops both endpoints before replacing live KV. The host adapter then restores a complete chunk prefix when possible, runs the suffix and publishes a new VRAM leaf. A failed VRAM allocation leaves the host path available.

Use the default SM86 build and greedy Qwen4 without MTP. By default indexed QSA models bypass both tiers at every length: the indexer updates state even before sparse selection starts. See [indexed checkpoints](#indexed-checkpoints) for the tested opt-in. Nonzero temperatures also bypass both tiers, including zero-token warmups. This profile supports ABI v1 BEGIN, NEXT and CANCEL with RAM or v1 disk. The [paged prefix build](regions.md#indexed-prefix-controller) adds whole or incremental saves, including raw and pooled QSA state. Use the legacy profile for asynchronous prefetch.

For RAM or v1 disk, set `Q4_SLOTS=N` for 1 to 1024 RAM slots, plus one scratch record. The default is 2. The binary path ends in `prefix-ram-N/qwen35` or `prefix-disk-N/qwen35`. For disk, generate a fresh `context.domain` as described below using the new pin, `prefix.patch` in place of the three legacy patches, and your exact model and settings. Use a dedicated directory and pass it on FD 3.

```sh
make -C llm-asm Q4_PROFILE=prefix Q4_DISK=1 Q4_SLOTS=4 test all
llm-asm/build/prefix-disk-4/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
    --serve-abi --no-mtp --context-cache --prefill-chunk 64 3<"$CACHE_DIR"
```

The build derives `prefix.domain` from the profile tag and the 32 input bytes. Use that derived file for tools that need the record namespace. The runtime profile also checks the sequence limit and K-quant mode. Different domains can overwrite the same disk slots, so keep directories separate.

The prefix tests run the patched ABI and VRAM controller with simulated transfers and forward passes. They compare TOKEN and END frames against cold runs, check live state and count forwarded tokens. With two RAM slots, A/B/A/A reports 0, 0, 8, 9 cached tokens for nine-token prompts and four-token chunks. The disk fixture checks restart and incompatible settings. Neither fixture runs a GPU.

## Checkpoints

By default each eligible host BEGIN looks up the longest complete token prefix strictly shorter than the prompt. The engine keeps its original chunk boundaries. It saves at most one new checkpoint at the last full chunk before the end, capped to fit the record. A prompt exactly one chunk long seeds later extensions. Shorter prompts bypass the cache. The upstream default chunk size is 512. READY reports the restored token count. Forward always runs on a nonempty suffix to regenerate the final hidden state, logits and per-step scratch.

By default the adapter sizes two slots, a scratch record and the CPU-visible DMA buffer from the model and sequence limit. See [capacity and asynchronous prefetch](async.md). A record includes the 80-byte core header, u32 IDs and a payload. The payload starts with position, two PLE predecessor IDs and a runtime profile. Then come each layer's used K and V rows or complete convolution and SSM buffers, followed by all nine PLE history rows. The engine waits for forward completion. Each copy waits for its semaphore. A failed save leaves the live forward state intact. The driver primitive has no recoverable DMA error or timeout result.

The [paged prefix policy](regions.md#price-host-restore-and-admission) can instead choose a cheaper prefix or recompute. It can skip GPU readback for a checkpoint that would cost more to save than it saves on reuse.

### Compare tiers in one prefix binary

Use at most one option per process. The prefix build accepts
`--context-vram-only` for just its resident controller, `--context-host-only`
for host checkpoints without the resident controller, and `--context-cache`
for both. The VRAM-only path reserves no host cache or staging buffer and
does not bind FD 3. It still applies the profile checks above. In the host
and combined modes a disk build uses RAM when FD 3 is absent. For a clean
comparison launch each process with the intended descriptors.

After installing the prefix profile, run `make integration-prefix` from
the repository root. It builds the engine and runs the ABI, disk, status
and [switch trace](../tests/qwen4_switch.py) with simulated devices.
The trace under `build/q4-mock-switch.jsonl` has no performance numbers.

For a real run, use a two-slot prefix disk build with a private domain
covering the specific weights, PLE file, prefix patch, engine build and
execution settings. Use the disk domain procedure below with the prefix
pin and patch. Do not use fixture binaries for inference.

```sh
make -C llm-asm Q4_PROFILE=prefix Q4_DISK=1 Q4_SLOTS=2 all
python3 -B tests/qwen4_switch.py llm-asm/build/prefix-disk-2/qwen35 "$MODEL" "$PLE" \
  --trials 6 --steps 16 > build/qwen4-switch.jsonl
```

Each trial rotates six profiles: cold, VRAM, RAM, host plus file, combined
and combined plus file. Each profile starts a fresh worker and directory.
Run A, A, B, A, B, C, D, A, then restart for A and an extension of A.
A one-character warmup precedes each stream. Use local `TMPDIR` for
disposable stores. The runner expects two RAM slots, eight file slots,
greedy FP16 KV, 512-token chunks, 4,096 positions and no MTP. Indexed weights require the QSA build.
It rejects wrong READY counts, absent disk recovery, unstable cold
outputs and differing TOKEN pieces. These pieces are the bytes exposed
by the ABI, not numeric token IDs or internal tensor checks.

Only a passing trial prints a JSON line. `begin_us` ends at READY,
`ttft_us` at the first TOKEN frame, and `request_us` at END. `wall_us`
includes process startup, warmup and exit. All are client measurements.
Repeated file reads may use the OS page cache. The simulated run verifies
the controller and protocol; measure GPU latency separately on hardware.

### Indexed checkpoints

With `Q4_PROFILE=prefix Q4_QSA=1` the host plan also captures the pinned
indexer's raw FP16 rows (256 bytes per token) and pooled rows (256 bytes per
four tokens) on each indexed trunk attention layer. The profile marks this
layout separately. Include the build switch and exact weights in a new disk
domain. Unaligned chunks, FP32 KV, incompatible indexer allocation, head
geometry or top-k disable caching for indexed models. A resident hit still
uses the upstream live KV and indexer prefix, not a host readback.

Use a separate `Q4_AUDIT=1` disk binary with the runner's `--audit` flag
to check delivered numeric IDs, call order, and a device round trip for each
host restore. FD 4 carries a stream of little-endian request, kind and value
records (`u32, u32, i64`). Kind zero is an ID or a negative byte count after
comparison; kinds 1–4 time lookup, restore, capture and put in nanoseconds.
The paged binary also emits kind 5 after a put (0 rejected, 1 whole,
2 incremental). On the region path, readback compares against the original
borrow so the audit cannot invalidate the parent before an extension.
A short write or failed comparison stops the diagnostic build. The audit
changes the workload; collect TTFT without it. The [4090 switch report](../benchmarks/qwen4/SWITCH.md)
includes reproduction commands, boundary cases and the first file read cost.
For the paged adapter see the [indexed device comparison](../benchmarks/qwen4/QSA.md).

### Cancellation recovery

Run the same two-slot disk audit with `--steps 3 --audit --cancel-after 1`.
After the warmup the runner interrupts the first A, the switch to B, and
the last A before restart. It requires an empty CANCEL acknowledgement,
then compares delivered pieces and numeric IDs with a separate uninterrupted
cold run. Even after cancellation, the next request must report the expected
prefix length. Choose a count strictly between zero and the generation limit;
the uninterrupted control must deliver more tokens than that. Keep these diagnostic rows separate from
TTFT and uninterrupted audits. `make integration-prefix` exercises the ABI
with simulated GPU state, including indexed sampling and MTP bypass checks.
The published 4090 measurements predate this cancellation test.

## Observe individual save attempts

Add `Q4_SAVE_STATUS=1` to a disk or paged build to emit a line on stderr
after each host save. The output directory gains a `-status` suffix.
The ABI stream on stdout is unchanged. Run the [failure and restart
fixture](test_save_status.py) on either installed revision:

```sh
make -C llm-asm Q4_SAVE_STATUS=1 test-disk
make -C llm-asm Q4_SAVE_STATUS=1 test-paged
make -C llm-asm Q4_PROFILE=prefix Q4_SAVE_STATUS=1 test-disk
```

The first two commands require the legacy source. The third requires the
prefix source. Example for request 1 at position 512:

```text
context.asm save req=0000000000000001 cut=0000000000000200 admitted=1 bound=1 errno=0000000000000000
```

Read request ID, token position and positive Linux errno as hexadecimal.
Require all three checks: **admitted=1, bound=1 and errno=0**. Admission
alone may be RAM only. A failed bind or missing directory yields bound=0.
After admission, errno is the negated `cc_status`: nonzero means failed or
uncertain persistence. On rejection (admitted=0) ignore errno: an earlier
operation's status can still be in the handle. The graph can continue.

Only attempted host writes produce events. Hits, bypasses and missing or
incomplete diagnostic lines do not confirm any save. Use a writable, drained
stderr destination. An event reports publication at that instant; later
eviction remains possible. This records prefill state, not sampler progress.

## Optional disk build

Generate a dedicated 32-byte binary namespace for one immutable model, tokenizer, PLE shard, engine revision, adapter format and run configuration. For example, on Linux with the model and PLE paths set:

```sh
set -e
sha256sum "$MODEL" "$PLE" llm-asm/context_q4.inc llm-asm/overlay.patch \
  llm-asm/async.patch llm-asm/parity.patch build/context.o > llm-asm/build/identity
printf '%s\n' 'db1c051 sm86 chunk=64 fp16 imma max_seq=4096 no-mtp' >> llm-asm/build/identity
openssl dgst -sha256 -binary llm-asm/build/identity > llm-asm/context.domain
make -C llm-asm Q4_DISK=1 test all
mkdir -p "$CACHE_DIR"
llm-asm/build/disk/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
    --serve-abi --no-mtp --context-cache --prefill-chunk 64 3<"$CACHE_DIR"
```

Use one writer per dedicated, trusted directory. The disk build binds eight slots only if inherited FD 3 is a directory. Otherwise it uses DRAM alone. Rebuild with a new namespace when inputs change. In particular, never reuse checkpoints made before the PLE fix. The engine cannot detect replacement weights behind the same namespace. It also checks chunk size, KV precision, IMMA mode and PLE presence at restore time.

## Use the page store

After generating `llm-asm/context.domain` as above, choose an empty, private directory. Use the same domain when converting a compatible v1 checkpoint. Do not mix both layouts in one directory.

```sh
make paged
make -C llm-asm Q4_PAGED=1 test all
mkdir -m 700 "$PAGED_DIR"
llm-asm/build/paged/qwen35 -m "$MODEL" --ple-gguf "$PLE" --gpu 0 \
    --serve-abi --no-mtp --context-cache --prefill-chunk 64 3<"$PAGED_DIR"
tools/ctx verify "$PAGED_DIR"
```

The build links the freestanding page store. It reserves two full states of RAM and eight of file capacity, rounded to 64 KiB pages. FD 3 must refer to an open directory for persistence. A failed bind leaves RAM available. The model adapter still owns GPU DMA and the regions that make up a resumable hybrid state.

Run `make integration-paged` after installation to compile the pinned overlay and exercise the simulated GPU path, including a restart through v1 and back. This gate does not run CUDA. [Local replay coverage](../docs/certification.md) separates the fixture and archived GPU logs from live CPU inference.

## Verification limits

`make -C llm-asm test-disk` runs the patched ABI loop, adapter and core with a byte tokenizer, simulated forward and memory copies. Each request starts a new process against one temporary directory. A, B, A, extended A, repeated extended A and original A must report 0, 0, 8, 8, 28 and 8 cached tokens. The test compares position, both PLE predecessors, K/V including poisoned tails, convolution, SSM and PLE history against separate cache-disabled runs. It checks these bytes before the first forward and after prefill, then compares every mock TOKEN frame and END. The 30-byte extension reaches the 32-position limit during decode.

`make -C llm-asm test-replay` uses Python 3.9+ and [local Git history](../benchmarks/README.md#verify-the-recorded-runs). It reads the [original 4090 traces](../benchmarks/qwen4-baseline/REPORT.md) and the [patched traces](../benchmarks/qwen4/REPORT.md). The original cache-disabled A/B/A runs diverge at generated ID 3 without warmup and ID 1 with warmup, even though each save and restore pair agrees. The patched runs must match all 100 IDs per request against the corresponding cold run. The logs include hit and device byte counts, but no raw token pieces or device buffers. This check does not execute the current engine.

On the target GPU, compare cold and enabled runs with identical flags and tokenized prompts A, B, A, then a divergent suffix. Use prompts longer than one chunk. Compare generated token IDs and the live KV, recurrence and PLE bytes at the same positions. Check READY counts, including zero for misses and sampled requests. Repeat across process restarts for disk. The mock cannot establish GPU ordering, allocation support, numerical parity or performance. See the [SM89 run](../benchmarks/qwen4/REPORT.md) for the tested model and settings.

## Scheduler and full-pipeline checks

`make integration` from the root builds two adapters. The Qwen4 overlay uses whole hybrid checkpoints. Separately, [scheduler.asm](scheduler.asm) wraps the upstream paged scheduler for fixed-stride, per-token KV records. Give these paths different domains. They have incompatible payloads.

`ctx_plan` takes the five `sb_plan` arguments plus a binding array with one {cache pointer, u32 prompt pointer, u64 prompt length} per slot. Keep prompt buffers and bindings immutable until completion or cancellation. It requests readahead for leading prefill rows. Run independent decode work before calling `ctx_complete(arena, row, bindings, scratch, capacity)`. A complete, stride-compatible first row enters `sb_complete`. Return 1 means the row was accepted, 0 means execute normally, and a negative value is a scheduler error. The test checks both cancellation and an insufficient scratch buffer.

The integration test transfers a simulated hybrid checkpoint across two TCP peer processes, prefetches the destination file, and starts a new ABI process there. It compares every TOKEN frame against cold execution. The normal GPU parity check is separate:

```sh
python3 tests/gpu_parity.py llm-asm/build/ram/qwen35 "$MODEL" "$PLE"
python3 tests/gpu_parity.py llm-asm/build/disk/qwen35 "$MODEL" "$PLE" --disk
```

For the disk command, generate the namespace with the runner's 512-token chunk, FP16 KV and 4096-token maximum. The runner uses a fresh directory, a single GPU and greedy generation. It checks token pieces and READY counts, not internal GPU bytes or timing.

To investigate a mismatch with caching disabled, run the [Qwen4 probe](../tests/qwen4_probe.py) against an SM86 or SM89 disk build. It compares A/B/A outputs and can also capture residuals and logits. The extra copies affect timing.
