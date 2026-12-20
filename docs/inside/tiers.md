# How a single checkpoint can live in VRAM, RAM and a file

Imagine a saved prompt whose state occupies four logical pages: `A B A C`. A is hot enough to have a GPU copy. B is in host RAM. C was evicted from RAM yesterday, but its bytes are still in a local file.

What kind of hit is that? The engine gets **one complete checkpoint**. The store reports a mixed hit because it used several sources to assemble it.

## One key, three places to read

The whole-record cache stores a payload as a unit. Build with `make paged` to link the page store instead. [`cc_create_paged`](../../paged.h) takes limits for slots, record size, page size, host memory and storage. Binding a directory adds a durable copy. A device mirror is optional.

In [`lookup`](../../paged/store.c), the store first finds the saved key. If the caller borrows a contiguous run already in RAM, it can return a view. Otherwise the store walks the page references in logical order and assembles the payload:

1. Download A from the device and verify the bytes.
2. Copy B from its resident host page.
3. Copy A from the first position in the assembly buffer. The GPU sees only one download for A.
4. Read C from its file extent and verify it.

For this example, device reads have priority. A bad device copy can fall back to a resident or stored copy. If a required page cannot be recovered, the lookup fails instead of returning an incomplete model state. The adapter can then run prefill again.

## Sometimes a hit costs more than a miss

A short prompt can be cheap to compute, even if its state takes many megabytes to read. The [planner](../../paged/policy.c) lets the engine supply costs for one distinct page in each tier and one input token. Use the same units for all four.

Suppose a device page costs 3 units, RAM costs 1, a file page costs 20 and evaluating a token costs 2. These are illustrative inputs, not measurements. In our example A has no RAM copy and B has no device copy.

```text
Restore A B A C    3 + 1 + 20 = 24 units
Recompute 8 IDs         8 × 2 = 16 units
Recompute 64 IDs       64 × 2 = 128 units
```

At eight positions the planner recommends recomputing. For a 64-position key with the same layout it recommends restoring. It counts A once. If a cheaper RAM copy of A appears, that changes the calculation. The purpose of `cc_tier_plan` is to let the engine decide **before** it pays for the reads.

## What shrinking a budget actually frees

A committed page and its fast copies have different lifetimes. Lowering the device limit can drop mirror entries. A file-backed checkpoint may survive with no retained host pages. Reducing the storage budget can remove entire checkpoints, and that change survives a restart.

A budget counts retained page data. It excludes the model, metadata, assembly scratch and pinned staging buffers. To release a CUDA allocation, reap outstanding tickets and call `cc_cuda_fit` at a request boundary. The [CUDA adapter](../../paged/cuda.cu) accounts for free VRAM and the requested reserve before rebuilding its mirror.

This mechanism only knows about states the engine published. It never watches an engine's live tensors for changes. Capture again when you want the new state to survive.

See the [tier API](../tiering.md), [policy test](../../tests/test_tiering.c) and [RTX 4090 allocation checks](../../benchmarks/p29-p37/REPORT.md#rtx-4090).

---

[Previous: Checkpoint engine](checkpoints.md) · [All articles](../README.md#how-it-works) · [Next: Paged storage](pages.md)
