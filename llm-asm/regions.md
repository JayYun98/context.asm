# Qwen4 paged region capture

Use [regions.mk](regions.mk) with the legacy controller at llm.asm
`db1c051`. From the repository root on Linux x86-64, with NASM, GCC,
binutils, Make, Git, patch and Python 3.9+:

```sh
sh llm-asm/install.sh /path/to/llm.asm
make paged
make -C llm-asm -f regions.mk FIXTURE=1 test-regions all
```

For the engine, generate a private [cache domain](README.md#optional-disk-build),
run `make -C llm-asm -f regions.mk all` and use
`llm-asm/build/regions/qwen35` with the [paged flags](README.md#use-the-page-store).
Use the same domain as an equivalent opaque build. The format is identical.

The ABI loop borrows the matched checkpoint until the next cache operation.
Only a hit validated and restored by the controller can be a parent. The
[adapter](q4_regions.c) checks the saved IDs and compares every previous K/V
row with the new snapshot before appending. It replaces the position, PLE
predecessors, runtime profile, convolution, SSM and PLE history. Cold saves,
changed rows and unsupported plans use a whole checkpoint. If the IDs changed
after restore or the store rejects capture, generation continues without
publishing the child.

This still transfers the full snapshot from the GPU. The [fixture](../tests/test_q4_regions.py)
checks storage and restart with simulated DMA. It does not establish GPU
parity or a speedup. QSA, MTP and sampled requests are outside this path.
