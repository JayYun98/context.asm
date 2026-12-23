# GPU tiering for the paged C ABI

Use one owner thread per cache. The existing v1 entry points, structs and file format still work. Build the core with `make paged`. Only the CUDA adapter needs the toolkit.

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_tiering.c build/libcontext-paged.a -o build/test-tiering
build/test-tiering
nvcc -std=c++17 -I. paged/cuda.cu tests/cuda/test_tiering.cu build/libcontext-paged.a -o build/test-tiering-cuda
build/test-tiering-cuda
```

The [CUDA test](../tests/cuda/test_tiering.cu) requires a visible device. It checks three simultaneous tickets in each direction, a short page, byte equality, prefetch and eviction. A missing device fails the test. Overlap on hardware depends on the GPU.

## Queue page transfers

1. Include [paged.h](../paged.h) and [paged/cuda.h](../paged/cuda.h). With the intended CUDA device current, call `cc_cuda_create(&api, page_bytes, device_bytes, depth, promote_after)`. Use a whole number of pages, depth 1 through 1024 and a positive promotion threshold.
2. Call `cc_set_async_device(cache, &api)`. Keep the same CUDA device current. Each lane owns one pinned page, a nonblocking stream and an event. The adapter reserves exactly `depth * page_bytes` host payload bytes plus `device_bytes` on the GPU. Do not share an adapter between caches.
3. Call `cc_transfer_submit(cache, key, index, CC_UPLOAD, &ticket)` for each zero-based page of an exact key. Upload snapshots RAM or synchronously reads and validates the file before queueing DMA. Use `CC_DOWNLOAD` for a device page. Check for zero before using the ticket.
4. Poll `cc_transfer_complete(cache, ticket, 0, out, capacity)` in any order. Retry only `-EAGAIN`, or set wait to 1. Success returns page bytes. A download checks the hash before writing to `out`. Pass NULL to warm RAM if space permits. Upload ignores `out`.
5. Detach with `cc_set_async_device(cache, NULL)` or destroy the cache before `cc_cuda_destroy(&api)`. Replacing either kind of device, detaching the store or destroying the cache drains and discards outstanding transfers.

Submit returns `-EAGAIN` for a full queue, `-EBUSY` for a shared page already in flight and `-ENOSPC` if no slot can be evicted. `cc_transfer_cancel` suppresses publication. Reap even canceled tickets. The staging page and device slot stay pinned until the fence retires. Cancellation returns `-ECANCELED` at completion. Replacement, eviction or a shadowing import returns `-ESTALE`. A retired ticket returns `-ENOENT`. A failed device read falls back to RAM or file on ordinary lookup.

## Control the next request

Set `cc_tier_costs` with `cc_tier_set_costs`. Supply RAM, device and file costs per distinct page and a positive recompute cost per token in the same units. NULL restores device-first v1 behavior. With costs set, a cheaper resident copy wins over a device read. Automatic promotion requires enough distinct requests and a cheaper device. A hotter LRU victim resists a colder admission and ages on each refusal.

- `cc_tier_plan(cache, key, &estimate)` compares restore cost with token cost times key length. Costs saturate at `UINT64_MAX`. A miss or a more expensive restore returns `CC_RECOMPUTE`.
- Call `cc_tier_prefetch(cache, next_key)` while doing other work. For `CC_PREFETCH_FILE`, reap with `cc_complete`. For `CC_PREFETCH_DEVICE`, reap with `cc_tier_progress`. A file hint (`CC_PREFETCH_HINT`) or zero needs no completion. Device prefetch queues at most one batch. Lookup and planning poll automatic transfers. Explicit tickets always belong to the caller.
- `cc_tier_borrow_exact(cache, key, &payload, &bytes)` returns `CC_RESTORE` for a validated borrow. On `CC_RECOMPUTE`, run prefill in the engine. Negative results are errors. The usual borrowed pointer lifetime applies.

## Choose a complete prefix

Use `cc_tier_plan_prefix(cache, prompt, limit, alignment, &plan)` when a shorter
RAM hit may beat a longer file hit. Set costs first. Supply all prompt IDs, the
last position the engine can safely resume from (inclusive, zero means none)
and a positive token multiple. A runner that needs at least one new forward
step sets the limit to prompt length minus one. Use an exact lookup instead
for states that contain logits for only one complete prompt.

The planner scans matching saved boundaries, including a staged import that
shadows a disk key. It counts distinct pages per candidate and adds the cost of
prefilling the remaining tokens. A tie with cold prefill returns
`CC_RECOMPUTE` with zero tokens; ties between cheaper restores favor the longer
cut. Internal comparisons retain full precision. Reported prices saturate at
`UINT64_MAX`. The planner reads no bodies and does not refresh the LRU.

```python
cache.set_costs(ram=1, file=60, token=10)
plan = cache.plan_prefix(ids, limit=len(ids) - 1, alignment=32)
hit = cache.match(ids[:plan.tokens], exact=True) if plan.tokens else None
```

A plan is neither a reservation nor a validated hit. Check the exact result,
then check engine state. On rejection, clear any partially installed state
and recompute. Existing longest-prefix calls still return the longest match.

For admission, plan a **future request ending at the candidate boundary**, then
call `plan.should_save(expected_hits=2, restore_cost=5, write_cost=45, retention_cost=1)`.
This compares the expected savings over the best existing path against the
one-time write plus the cost of displaced capacity. Here two means two
predicted returns, not two measured hits. All prices are caller estimates in
one unit; include host-to-device transfer in the per-page prices if relevant.
The decision does not write or evict anything. Avoid saturated prices for
admission: the reported total is a lower bound in that case.

## Change live budgets

`cc_tier_limits(cache, ram, device, storage)` rounds byte limits down to pages and clamps to configured capacities. Use `UINT64_MAX` to restore a ceiling. Read actual limits and usage with `cc_metrics_read`. Device usage includes outstanding reservations. These limits cover retained pages. Adapter allocations, metadata and transient I/O buffers are separate. To free CUDA allocations, detach and destroy the adapter.

Shrinking the device mirror demotes pages into free RAM when possible. Stored pages can fall back to file. A limit below pinned slots or a staged import returns `-EBUSY`. Shrinking storage or RAM without backing **evicts checkpoints** in LRU order. Storage evictions publish a replacement catalog and survive restart. A shrink that would empty a nonempty file catalog returns `-ENOSPC`. Reopen with the original capacity and reapply live limits.

To release the allocation itself, call `cc_cuda_fit(cache, &api, page, ceiling, depth, threshold, reserve)` at a request boundary. Use a zeroed adapter for initial setup or the one already attached to this cache. Keep the CUDA device current. The adapter reads free VRAM, adds its current allocation, subtracts `reserve` and rounds down to whole pages up to `ceiling`. Reap all tickets before calling it. A size change discards the mirror and rebuilds it. A zero target detaches it. If allocation fails, the cache can still serve RAM and file hits. Retrying after pressure drops can grow the mirror again.

Run `make test-cuda` for a real round trip. The [RTX 4090 receipt](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/4090.json) includes the busy, release and reattach cases. It uses an intentionally high reserve to force pressure without filling GPU memory.
