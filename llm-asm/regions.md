# Qwen4 paged region capture

Use [regions.mk](regions.mk) on Linux x86-64 with NASM, GCC, binutils,
Make, Git, patch and Python 3.9+. Run these commands from the repository root.

## Indexed prefix controller

Install the `27dd4b6` pin and test the patched ABI with simulated GPU transfers:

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
and chunks divisible by four. Audit readback and async prefetch are
unavailable in this build. Use the regular Makefile with
`Q4_PROFILE=prefix Q4_PAGED=1 Q4_QSA=1` for whole saves.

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
Both use simulated DMA. The engine still transfers the entire GPU snapshot.
These checks do not establish GPU parity or a speedup. MTP and sampled
requests bypass the cache.
