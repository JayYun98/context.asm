# Inference state roadmap

[Product design](PRODUCT.md) · [Build and test](CONTRIBUTING.md) · [Measured runs](benchmarks/README.md)

A checked item has evidence at the stated boundary. A device fixture does not establish hardware performance.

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

## Next decisions, in order

- [ ] **GPU switch:** run the [same trace](tests/qwen4_switch.py) with one physical GPU and compatible weights. Keep cold, VRAM, RAM, host plus file and combined paths separate. Compare TOKEN pieces and READY counts first. Add numeric ID and device-state probes before claiming internal parity. Measure GPU time, peak VRAM and host memory.
- [ ] **Calibration:** fit page and token costs per engine and length. Validate on held-out coding traces. Include middle edits, one-off prompts, eviction, cancellation, model reload, write cost and p95. Retain explicit configuration until automatic pricing beats the best simpler path.
- [ ] **Hybrid integration:** connect region capture to an engine with a verified layout. Check parent identity, PLE, convolution and SSM against full captures after restart. Exercise QSA raw and pooled state on both sides of the sparse boundary before enabling it. Verify MTP and sampling separately.
- [ ] **Ordinary KV comparison:** match kvpack's durability on the same CPU and NVMe. Vary size (128 MiB, 512 MiB, 1 GiB), changed fraction (1%, 10%, 50%), and catalog size (1, 16, 256, 1,024). Separate RAM hits, OS cache and physical reads.
- [ ] **Distribution:** decide project licensing with the maintainer. Keep upstream notices and optional build requirements visible.
