# P21–P28: local acceptance plan

Baseline: `5d0cdae` (C ABI 1, CTXASM01). Local execution only. One owner per cache and directory. No paid instance, remote benchmark, merge or release. Start 2026-12-18 19:08:46 UTC. Observe and improve the running software for at least twelve hours, finish within twenty-four. Treat timing as local evidence, not a hardware or competitor claim.

## Gates

1. **P21**: Identical pages, including repeated pages within one checkpoint, occupy one physical slot per store. Compare bytes before sharing. Verify unique vs logical bytes through the API and the real files.
2. **P22**: Create a branch from a base, change a range across two page boundaries without copying unrelated pages, and recover both after restart. Verify stale writers, capacity failures, interrupted publication and corrupt content cannot silently create valid-looking state. Old v1 files and peer transfers must still work.
3. **P23**: Submit without waiting, poll and reap actual io_uring reads. On a host that denies io_uring, retain a working fallback and identify it in telemetry. Exercise short reads, stale completion, rebind and teardown. Never label page-cache reads NVMe timings.
4. **P24**: Automatically promote and demote across budgeted GPU/device, RAM and file tiers. Validate actual bytes and limits after pressure, on device failure and after a process restart. Record Apple unified memory separately from discrete VRAM.
5. **P25**: Enumerate, verify and migrate real checkpoints using the CLI. Reject corrupt, truncated or incompatible records without replacing good state. Verify transfers in both directions with v1.
6. **P26**: Observe the live inference cache in a real terminal, including narrow/redirected output, refresh, quit and interruption. Show measured counter values and label unavailable tiers.
7. **P27**: Python and Rust clients write, restart and read through the real shared library. Check binary payloads, invalid input and interop.
8. **P28**: Publish a repeatable engine conformance gate. Compare every generated token, including late mismatches, against an independent cache-off control. Distinguish live llama.cpp, the llm.asm adapter fixture and archived GPU evidence.

## Execution order

- Read poteto-mode and project rules. Pin the ABI and the pre-change Linux executable, record oracle IDs before altering the adapter. Check sandbox ring access and available device APIs.
- Keep the native NASM codec as the single owner of the portable record. Prototype a shared page backend versus direct file replication. Design for immutable page references and atomic publication; avoid mutable parent chains.
- Isolate the asynchronous reader behind a bounded C contract; integrate with one owner of page lifetime and budgets. Build each change, inspect behavior, then commit.
- Drive CLI, bindings and engine tests through the published contract. Keep telemetry read-only. Inspect the complete diff including tool output and docs with an independent reviewer.
- Run the model matrix, recovery and long-lived pressure workloads. Iterate on observed defects and bottlenecks. Preserve raw results and a replay command. Finish with a clean local branch and README.

## Measurement rule

Use identical release engine libraries, GGUF hashes, tokenizer, prompt order, thread count and generation count. Compare cache off, original contiguous v1 and the new implementation. Interleave modes over at least five rounds; report median and spread, TTFT, decode rate, end-to-end time and actual reused work. Cold content and a warm OS page cache are different states. Any differing ID, truncated response, unmatched prompt or failed admission invalidates that speed comparison. Do not call overlapping noise bands a win. A separate diagnostic pass must account for the time spent in inference vs loading, hashing, serialization and file I/O.

The baseline covers Stories15M attention and Mamba 130M recurrence. Extend the workload if local capacity allows and use a sustained replay to catch growth, churn, stale state and restart defects that a single replay cannot expose.
