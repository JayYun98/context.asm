# Inference state roadmap

[Product design](PRODUCT.md) · [Build and test](CONTRIBUTING.md) · [Measured runs](benchmarks/README.md)

A checked box means the linked path has evidence at the stated boundary. The GPU runs are separate from host and simulated device tests.

## First integration on develop

- [x] Define the engine, checkpoint store and placement policy boundaries in PRODUCT.md.
- [ ] HiCache: look up candidates without reading their bodies twice; publish bounded groups; verify K/V before restoring into the host pool.
- [ ] llm.asm: add an opt-in 27dd4b6 integration alongside db1c051. Preserve native prefix hits. Exercise A/B/A, stale endpoint invalidation and unsupported profiles without a GPU.
- [ ] Hybrid capture: reuse immutable ranges, append KV and replace recurrent state. Reopen the child and reject invalid inputs without damaging the parent.
- [ ] Placement: compare valid prefixes by restore plus remaining prefill. Skip saves whose expected incremental value cannot pay for the write.
- [ ] Workload: test a switch, extension, early edit, eviction and restart. Record actual hits, incorrect restores, reads and writes separately from estimated costs.

## Hardware and adoption

- [ ] Run the same Qwen4 model with cache off, resident only, host only, file and combined paths on one GPU. Check cold and restored IDs before timing.
- [ ] Validate QSA raw and pooled index state across the sparse-selection boundary before enabling that profile. Add separate MTP and sampling coverage.
- [ ] Compare with kvpack on ordinary KV, equal durability and the same machine. Separate warm RAM, OS cache and physical NVMe.
- [ ] Calibrate page and prefill costs by engine profile. Test drift and cancellation before using automatic tuning in the hot path.
- [ ] Evaluate multi-point saves on actual code edits; report trace-wide GPU time, not only hit latency.
- [ ] Decide distribution licensing with the maintainer. Keep upstream notices and optional build requirements visible.
