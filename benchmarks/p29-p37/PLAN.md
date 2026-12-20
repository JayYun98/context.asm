# P29–P37 · release criteria (base fb4ead9)

User scope: implement named sessions through demand-paged GGUF. Local real generation interrupt/resume equivalence and speed. Validate GPU paths on Vast.ai within a single USD 0.50 incremental cap. Update README.

1. P29 Named, durable sessions with safe CRUD and explicit lifecycle, file lock and atomic publish.
2. P30 Actual generation boundary, sampled token/RNG/grammar history and engine state, resume in a new process, refuse incompatible options and torn checkpoints. Test greedy and seeded sampling.
3. P31 Snapshots and branches share immutable state, reversible checkout, diff and rollback.
4. P32 Detect changed pages and only persist changes. Verify recovery on interrupted update and shared-page lifetime.
5. P33 Multiple asynchronous DMA requests, completion, bounded GPU buffers and real CUDA checks, keep existing APIs.
6. P34 Memory pressure and restore/recompute aware admission, prefetch, eviction, device/host/file budgets.
7. P35 Move a live session at a generation boundary. Only transfer missing verified pages; require durable destination before acknowledging handoff. Exercise local peers.
8. P36 Actual pinned llama-server slot integration, SDK, live terminal session management.
9. P37 Immutable GGUF range-backed expert reads on local NVMe, strict length/digest and revision checks, offline failure, restart, prefetch and engine integration.

## Workstreams

- [x] Pin baseline, inspect existing CLI, ABI, adapter, tests, CUDA and local engine assets.
- [x] Implement separate GPU queue and policy, range loader and session paths.
- [x] Serialize publication per session store. Keep CTXASM01 stable.
- [x] Check generation, crash recovery, transfer and restart. Keep the last committed head visible until publication.

## Decision rule

Hypothesis: resuming a deterministic generation in the same execution profile preserves every ID with less remaining engine work than generating from the start. Fail on missing IDs, missing real restoration, incompatible state acceptance or undisclosed output replay. Compare an uninterrupted invocation to a prefix stopped and a fresh process resumed. Record all IDs, wall time, model load, save/load and timed continuation separately; compare matched generation lengths and time to next ID across alternating trials. Include a previously unseen stop position. No throughput inference across different engines or hardware. GPU scope is real DMA/controller verification and inference if practicable. Do not extrapolate large-model throughput from small fixtures.

## Result

[Measured results and reproduction](REPORT.md). All local continuation IDs matched. The second worker skips prefill, but the total time of both workers exceeded an uninterrupted generation in all six short profiles. The GPU replay covered a fixed input with a restricted digest index. No test here establishes generative equivalence across different engines or hardware.
