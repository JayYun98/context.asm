# Inference state roadmap

[Product design](PRODUCT.md) · [Build and test](CONTRIBUTING.md) · [Measured runs](benchmarks/README.md)

A checked item has evidence at the stated boundary. A device fixture does not establish hardware performance.

## Local v1 readiness

See [V1.md](V1.md) for the release scope, commands and outstanding decisions.

- [x] Exercise both installed ABIs and migrate a pre-v1 fixture through a relocated CLI.
- [x] Refuse to initialize over missing session metadata. Audit each published generation with `ctx verify-sessions`.
- [x] Check the paired promotion rule on held-out data. The rule does not select a new default.

## First integration on develop

- [x] Define the engine, checkpoint store and placement policy boundaries in [PRODUCT.md](PRODUCT.md).
- [x] HiCache: inspect candidates without reading bodies twice, publish bounded groups and verify K/V. [Local results and limits](benchmarks/hicache-local/REPORT.md)
- [x] llm.asm: offer the pinned 27dd4b6 controller alongside db1c051. Preserve VRAM hits, invalidate stale endpoints and bypass unsupported profiles. [Controller tests](llm-asm/test_prefix.py)
- [x] Hybrid capture: reuse immutable pages, append KV and replace recurrent state through [C and Python](docs/paged.md#incremental-capture). [Check restart and failure rollback](tests/test_regions.c).
- [x] Placement: [price complete prefixes](docs/tiering.md#choose-a-complete-prefix) against prefill. [Decline unprofitable writes](llama-cpp/README.md#price-restores-and-save-intermediate-cuts) using caller estimates.
- [x] Workload: exercise a switch, extension, middle and early edit, eviction, rejection and restart. [CPU comparison](benchmarks/switch/REPORT.md) · [real model tests](llama-cpp/test_paged_driver.py)

## Further work landed with the first integration

- [x] [Group aligned saves](benchmarks/switch/REPORT.md#publishing-multiple-cuts-together) within a byte budget. Compare the same cuts, reads, writes and output IDs, including a single-slot fallback.
- [x] [Distinguish RAM acceptance from disk publication](llm-asm/README.md#observe-individual-save-attempts). Exercise bind failure, file-size limits and restart with simulated GPU transfers.
- [x] [Isolate six Qwen4 tier configurations](llm-asm/README.md#compare-tiers-in-one-prefix-binary) in one executable. Run `make integration-prefix` with the patched ABI controller and a mock device.

## Evidence from the next round

- [x] **GPU switch:** [six modes on one RTX 4090](benchmarks/qwen4/SWITCH.md), with separate timing and audit runs. Compare READY, TOKEN pieces, numeric IDs, restored device bytes and sampled memory. Indexed Qwen4, FP16 KV, greedy, no MTP. A repeat favors VRAM; returning to A after B benefits from two additional RAM slots.
- [x] **Hybrid state:** exercise incremental KV plus replacement PLE, convolution and SSM on the [legacy paged fixture](llm-asm/regions.md). Separately audit raw and pooled QSA state across the sparse boundary on the pinned prefix build. See the indexed device check below for incremental capture.
- [x] **Cancellation:** [interrupt live ABI requests](llm-asm/README.md#cancellation-recovery) before a repeat, a switch and a worker restart. Check the six modes against an uninterrupted control with simulated GPU state. Confirm indexed MTP and sampling requests bypass checkpoints.
- [x] **Placement:** [fit and replay costs offline](benchmarks/calibration/README.md) on Stories15M. Compare against simpler choices on a separate, hand-written coding trace. Charge discarded work and process reload separately. Keep pricing opt-in.
- [x] **Ordinary KV:** [compare with pinned kvpack](benchmarks/ordinary-kv/README.md) on identical synthetic KV inputs, varying size, append fraction and catalog size. Measure the effect of skipping full staging on [writes and live hits](benchmarks/ordinary-kv/COPY.md) and [restart](benchmarks/ordinary-kv/REOPEN.md) in a local Linux guest.

- [x] **Indexed device capture:** [two RTX 4090 spot runs](benchmarks/qwen4/QSA.md) compared whole, incremental and priced saves with restart and cancellation. Both hosts restored indexed states across the sparse boundary. Check saved payloads, readbacks and cold IDs. The host copy fix reduced summed TTFT in one paired trial. Keep admission opt-in.
- [x] **Evidence tools:** compare [disjoint session splits](benchmarks/calibration/README.md) and [read counters on reopen](benchmarks/ordinary-kv/README.md). Synthetic sessions and advisory eviction do not settle the field or NVMe questions.

## Available for integration

- [x] [Rust](bindings/rust/README.md): batch writes, typed region updates, prefix planning and admission. Verify rollback, reopen and borrow lifetimes.
- [x] [Indexed prefix capture](llm-asm/regions.md#indexed-prefix-controller): append K/V, raw QSA and pooled QSA across 2,048 → 2,052 tokens. Compare full bytes with whole saves after reopening on simulated DMA.
- [x] [Optional host pricing](llm-asm/regions.md#price-host-restore-and-admission): select a cheaper saved cut or recompute, skip unprofitable readback and repair rejected targets. Test switches, cancellation and restart on the simulated ABI.

- [x] [Public coding history replay](benchmarks/calibration/README.md#prepare-public-coding-agent-histories): six independent repositories, one held out of scoring. Measure a separate forced edit, displacement, cancellation and reload trace. Fitted prices missed the p95 criterion.
- [x] [Page fill, retention and overlapping saves](benchmarks/qwen4/SAVES.md): measure mixed restores, durable publication and suffix overlap separately. Keep the worker opt-in.
- [x] [Host staging and page I/O](benchmarks/qwen4/HOST.md): profile writes, direct restore and bounded file reads on the indexed partial path. Keep direct staging opt-in.
- [x] [Partial indexed capture](benchmarks/qwen4/PARTIAL.md): compare append traffic, restore readbacks, payloads and IDs to whole saves on a 4090, including three interleaved coding histories.

- [x] [Frame reuse and suffix dispatch](benchmarks/qwen4/SUFFIX.md): check repeated eviction, ordered writes and synchronous fallback with simulated device transfers.

## Next decisions, in order

- [ ] **Save crossover:** repeat the fixed-cut suffix sweep on a real GPU with the new store. Require held-out timings, cold token parity and reopened bytes before selecting a default.

- [ ] **Admission and placement:** collect longer field traces with observed edits, displacement, cancellations and reload. Test whether admission changes reuse at fixed memory. Require lower total time without a p95 regression before changing defaults.
- [ ] **GPU:** extend beyond 4K and repeat the paired timings. Measure kernel time and peak allocation separately from sampled device utilization. Compare deferred and selective saves on longer sessions.
- [ ] **Hybrid scope:** validate immutable history on additional kernels before extending partial capture. Keep sampled and MTP requests cold until separate state and continuation checks pass.
- [ ] **Storage:** compare matched durability and integrity settings on native x86-64 with a common NVMe. Separate OS cache hits from verified physical reads. Revisit peak RSS and multi-cut work on long appends.
- [ ] **Distribution:** decide project licensing with the maintainer. Keep upstream notices and optional build requirements visible.
