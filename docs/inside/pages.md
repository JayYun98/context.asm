# Why changing two bytes can write two pages

A checkpoint holds three 4 KiB pages. Fill the first with `a`, the second with `b` and the third with `c`. Now fork the checkpoint and replace two bytes at offset 4,095 with `XY`.

With zero-based offsets, X lands on the last byte of page one and Y lands on the first byte of page two. A two-byte edit replaced **two pages**. The third page did not change.

```text
Original    [ A ][ B ][ C ]
Branch      [ A′][ B′][ C ]
                        ↑
                same stored page
```

There are six references but only five unique page bodies. At 4 KiB each, the two checkpoints need 20 KiB of page data instead of 24 KiB. That calculation excludes the index. Try the [Python example and Rust reader](../paged.md#create-a-branch) to reproduce the five-page result.

## How a branch keeps its parent’s bytes

The caller gives [`cc_fork`](../../paged/store.c) an exact base key, a target key, a new length and ordered byte edits. The store shares unaffected pages and constructs replacements for touched regions. A hash narrows the search for duplicates. Length and a byte comparison decide whether a page really matches.

That distinction matters when two edits lead to data that is already present elsewhere. A page can be dirty relative to its parent but still need no new disk payload. Dropping the parent releases its references. C remains reachable from the branch.

## A growing sequence shifts everything

The first session writer compared page zero with page zero, page one with page one, and so on. In a growing sequence, a short insertion near the front shifted later bytes. Identical state crossed different page boundaries and escaped that comparison.

The [session packer](../../bindings/python/context_asm/alignment.py) tries a bounded forward search for entire 16 KiB pages from the previous save. It groups reusable pages, stores the remaining fragments and appends the logical offsets with a `CTXMAP01` trailer. On read, it reconstructs the original byte order before the session checks its digest. If the search fails or the layout would exceed the record limit, it can keep the original layout.

In the [4,096-token Stories15M trial](../../benchmarks/sessions/REPORT.md#what-changed-on-disk), the final save went from 28,523,654 to 6,346,654 new page bytes. That is **22.24% of the logical checkpoint**. Short Mamba saves still wrote 100%. The engine serialized a full state in both cases. These counters measure page bodies, not physical SSD writes.

## What a crash can interrupt

A replacement needs room for both the current and incoming state. [`pc_commit`](../../paged/storage.c) syncs new page data before it replaces the catalog. A directory sync makes the new name durable before the old extents can be reused. If a sync fails after rename, reopen the store to check which generation is visible. The [fault tests](../../tests/test_paged_crash.c) interrupt writes and publication at six points.

## Estimate before you repack

The store accepts powers of two from 4 KiB to 1 MiB. A smaller page can isolate tiny edits, but it adds references to the index. A larger page reduces bookkeeping but can waste space on a short tail. Close the writer and use the store from the Python example:

```sh
tools/ctx estimate build/branch-test --page-bytes 4096 16384 65536
tools/ctx migrate build/branch-test build/repacked --to paged --page-bytes 16384
tools/ctx verify build/repacked
```

[`estimate`](../../tools/ctx_admin.py) compares fresh layouts without rewriting the source. It estimates page slots and catalog bytes, not latency. Migration can also convert to or from whole v1 records. It writes a new directory and compares exported records before publishing it. Choose an unused destination and keep the source until the engine opens the new store.

---

[Previous: Hierarchical memory](tiers.md) · [All articles](../README.md#how-it-works) · [Next: Async I/O and transport](transport.md)
