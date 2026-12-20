# When the weights are larger than VRAM

Suppose you save a 16,000-token conversation to disk and free its GPU buffers. Can you now load a 26.15 GiB weight file on a card with 23.99 GiB of VRAM?

Saving the conversation frees space, but the weights alone still exceed the card. The main library stores inference state. The experimental runners explore a different question: which parts of a model have to occupy the GPU at the same time?

## Qwen4: keep a host copy and move the hot set

A mixture-of-experts model routes each token to a subset of experts. The [Qwen4 Ultra runner](../../experimental/qwen4/README.md) keeps an immutable copy of every expert in pinned host RAM. It also places some complete expert slabs in VRAM. A host-only expert remains accessible to the GPU. This path does not read a fresh weight file for every token.

The [NASM counters](../../src/experts.asm) track routing decisions and age earlier activity. At a forward boundary the [pool](../../experimental/qwen4/pool.cpp) compares frequently used host experts with colder GPU residents of the same size. A challenger must clear a margin before it can replace a resident. This keeps small changes in the traffic mix from triggering a swap every step.

The pool can also lend memory to the growing KV cache. Before unmapping a region it must stop pointing the engine at those GPU addresses. It publishes the host pointers, hands the physical memory to the KV allocator and rebuilds GPU copies when the allocation returns.

In the [RTX 4090 comparison](../../benchmarks/README.md#qwen4-on-an-rtx-4090), both builds used the same Strata kernels and generation loop. Prompt reuse was off. The ordinary timing run did not require a loan. A separate pressure test forced **160 MiB** to move to KV and back. That experiment establishes a memory management capability, not the cause of a decode speed difference.

## DeepSeek: make a missing weight range explicit

The [DeepSeek driver](../../experimental/deepseek/README.md#optional-http-ranges) tackles the cost of staging a large GGUF set. A manifest identifies the revision and the byte ranges the reader can request. The launcher prepares dense data first. Later a routed expert or Engram lookup can ask for a range whose contents are still missing.

The [range store](../../experimental/deepseek/range_store.py) checks the response bounds and digest, writes the verified bytes and syncs them before recording completion. A later process rechecks cached data on first use. A request for one expert matrix can trigger bounded prefetch of related matrices. Offline mode fails on a miss. A download budget limits requested bytes during a run; it does not evict old ranges from disk.

The [restricted 4090 replay](../../benchmarks/deepseek/REPLAY.md) generated the same four IDs for one fixed input across 11 requests. This is useful evidence for the reader and the prefix restart. The manifest cannot cover arbitrary prompts or establish full-model throughput.

## Two smaller experiments isolate the boundaries

**Apple Metal.** The [Metal test](../../tests/metal/README.md) passed pages between a Linux process and a private GPU buffer on a Mac through a local bridge. It compared bytes and checked a CPU continuation after restart. It did not run the model on Metal.

**UEFI.** The [assembly storage module](../../experimental/uefi/cache.asm) uses EFI Block I/O before boot services end. Two slots let it write the incoming body before committing its marker. The [QEMU fixture](../../experimental/uefi/README.md) wrote a 128 MiB synthetic snapshot and checked every byte after a cold boot. The firmware module stores one latest snapshot. Prefix lookup remains the core's job.

If your engine already fits its model and you only need to reopen a prompt, start with the [checkpoint library](checkpoints.md). None of these four experiments is a prerequisite.

---

[Previous: Observability and developer tools](observability.md) · [All articles](../README.md#how-it-works)
