# 1214 comparison, P13–20 (base c1a3389)

1. Pin the seven Unsloth UD-Q2_K_XL shards. No alternative quant, Engram or drafter. Check a 4090 with at least 192 GB container RAM and a 500 GB NVMe allocation.
2. P13–19: one Linux process owns the VRAM/RAM budget, on-demand expert reads, async NVMe queue with a usable fallback, CPU/GPU expert execution, DeepSeek 4.1 loader, Engram row cache and optional persistent prefix state. Verify warm reuse and pressure or read failure separately.
3. P20: native context.asm driver vs stock Maya, llama.cpp and Strata where the loader accepts exactly those weights. Keep loader failures and retired versions explicit.
4. Use identical pre-tokenized inputs, one sequence, 4096 context, greedy, no speculative decoding, prefix reuse or lossy expert skipping. Warm up, then alternate prose and code three times. Record every ID, first divergence and absolute positions equal. Compare wall time to first ID and remaining IDs/s across all engines. Test full token identity independently of timing. A speed claim requires comparable work, a gap outside run spread and evidence of the limiter. A median above 20 tok/s is a target, not a pass condition for parity.

Owner: main thread (runtime, model, integrated tests and paid host). Independent llama.cpp and Strata adapters own separate files. All engine runs serialized on one card. Acceptance requires real loading and complete token traces; a successful build is insufficient.
