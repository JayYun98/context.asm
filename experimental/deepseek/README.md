# context-ds41

Experimental Linux x86-64 driver for DeepSeek-V4.1-Flash-1214 GGUF. The [RTX 4090 replay](../../benchmarks/deepseek/REPLAY.md) used a restricted set of weight ranges for one fixed input. The [full model comparison](../../benchmarks/deepseek/REPORT.md) remains incomplete.

## Build and run

Use an isolated working directory. The example assumes this repository is checked out at `app/` and the pinned Maya source at `maya/`. Install CMake, Ninja, NASM, a CUDA development toolkit, liburing-dev, libssl-dev and a C++20 compiler. The target defaults to SM 89. The build extracts [Maya e625ac9](https://github.com/mw00/project-maya/tree/e625ac9a3438a1bc647d616028f574f738eb926e) into the output directory, retaining its license. It does not modify the Maya checkout.

```sh
git clone https://github.com/mw00/project-maya maya
git -C maya checkout --detach e625ac9a3438a1bc647d616028f574f738eb926e
bash app/experimental/deepseek/build.sh maya ctx
bash app/experimental/deepseek/test.sh ctx
```

For a local directory `weights/` containing exactly the seven original GGUF files:

```sh
(cd weights && sha256sum -c ../app/benchmarks/deepseek/SHA256SUMS)
python3 maya/tools/ds4/pack_gguf.py --model weights --out pack
mkdir -m 700 prefix
ctx/context-ds41 pack 32 150 4096 prefix
```

Arguments: pack directory, CPU threads, host cache budget in decimal GB, maximum context and optional private checkpoint directory. Use one writer per directory and a new directory for each immutable model and execution profile. The backend identity includes filenames, sizes and geometry, not the weight contents. Omit the directory to turn prefix reuse off.

After `READY`, send `GEN 32 id,id,...` on stdin, substituting the input token IDs. The driver emits one `T id` per greedy output, including past EOS, then `DONE`. Send `QUIT` to close. The [prompt generator](../../benchmarks/deepseek/prompts.py) uses the tokenizer from the pack.

## Ownership and limits

- The driver links the Maya DeepSeek loader, Engram hash/row cache, CPU/GPU routing, placement and CUDA kernels. Active KV stays on device. Context size and free VRAM after allocation determine space for resident experts. `CTX_DS41_RESERVE_MIB` sets additional headroom via the backend's reserve option. `CTX_DS41_PROFILE` selects a read-only routing profile.
- RAM is divided between Engram row payloads, optional two-slot prefix storage plus scratch, and the expert store. This budget excludes runtime buffers, metadata and the OS page cache. The expert reader batches demand reads per slot and dispatches speculative reads one at a time. A failed or unavailable ring falls back to NASM pread64, then the backend reader. These are host reads, not GPU direct storage.
- With checkpoints, the driver serializes the prefix before the final input token through the NASM cache. Hits reload the saved state and recompute logits from the remaining input. A record is limited to 512 MiB including ids and header. A failed checkpoint or invalid restored state terminates the request process. See the [cache format](../../docs/cache.md).

## Optional HTTP ranges

The [RTX 4090 replay](../../benchmarks/deepseek/REPLAY.md) includes a limited manifest and commands for one fixed input. That v2 manifest pins individual Engram rows and rejects all unlisted ranges. Use the v1 publisher below for a model you have verified in full.

Build and runtime default to local files. Use Linux x86-64, Python 3.10+ and the Maya revision above. Run the CPU checks from the parent of `app/` with a short writable build path. They use NASM without liburing, the pinned packer, ExpertStore and EgReader, a generated GGUF and an HTTP server on loopback.

```sh
bash app/experimental/deepseek/test_ranges.sh maya ctx-test
CTX_DS41_RANGES=ON bash app/experimental/deepseek/build.sh maya ctx-range
bash app/experimental/deepseek/test.sh ctx-range
ctx-range/context-ds41 --ranges   # prints ds41-ranges-v1
```

The publisher needs the complete original GGUF set and trusted checksums for that revision. This command reads each shard, checks its SHA-256 and writes a local index. Distribute the index and provide its printed SHA-256 through a trusted channel. Whole-file checksums alone cannot authenticate arbitrary partial responses.

```sh
rev=d84dcdef7b153330554f89c54070152486b12b8f
python3 -B app/experimental/deepseek/ranges.py publish --maya maya --revision "$rev" \
    --weights weights --sums app/benchmarks/deepseek/SHA256SUMS --manifest model.json
```

On the inference machine, set `PIN` to that trusted digest. Set `BASE` to the HTTPS shard directory template, for example `https://host.example/models/{revision}/UD-Q2_K_XL`. The launcher substitutes the exact revision and appends each shard name. Only loopback also accepts HTTP. Use a server that returns identity-encoded 206 responses with exact Content-Range and Content-Length. No credentials or signed URLs belong in the index.

```bash
args=(--maya maya --revision "$rev" --manifest model.json --pin "$PIN" --cache /nvme/ds41)
python3 -B app/experimental/deepseek/ranges.py run "${args[@]}" --base "$BASE" --prefetch 2 \
    --budget 30000000000 ctx-range/context-ds41 32 150 4096
```

The launcher prepares the dense weights, creates a temporary Maya pack and starts the same stdin protocol. Keep the launcher alive. Use a private local filesystem with sparse files and flock. One launcher owns each manifest directory. Never open the `.part` files in another engine or modify the cache while it runs.

When the origin issues a shard-wide HTTPS redirect on HEAD, `--resolve-once` keeps the resolved URL in memory and reuses HTTPS connections. Leave it off for per-range redirects. A restarted process revalidates local bytes and resolves new URLs when needed.

- The original seven shards require about 8.48 GB of dense data before READY. Expert reads fetch one matrix. A requested expert predicts its other matrices in the same layer. `--prefetch 0..8` bounds outstanding speculative blocks (default 2, two workers). Engram uses blocks of 1,024 rows. Up to eight transfers share the HTTP payload budget per invocation. Storage grows with use up to the full model. There is no eviction.
- The launcher checks block hashes before writing, syncs data before its receipt and rechecks cached blocks on first use after restart. Rerun online to repair missing or corrupt blocks. `--offline` replaces `--base "$BASE"` and refuses any miss. A failed demand read invalidates the process. Discard a request without DONE.
- The adapter disables expert placement in VRAM, migration, speculative Maya reads and chunked prompt routing. It uses buffered file descriptors, guards pread and the native readers, and denies access to Maya's file mappings. A CPU fallback without a store slot uses temporary verified buffers. This mode ignores inherited `DS4_*` and `MAYA_DS4_*` overrides. Use a separate prefix directory per profile. The manifest pin participates in prefix identity.

For GPU verification, feed the same short `GEN 4 id,id,...` and `QUIT` to a fresh online run and then a fresh offline process on the same cache without prefix reuse. Compare every T line, require DONE, zero skipped and failed reads, and `http_requested=0` offline. Compare with a local full pack using the same GPU and routing settings if available. A different placement can change floating point results. A fresh empty cache must fail offline before READY.
