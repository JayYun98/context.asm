# context-ds41

Experimental Linux x86-64 driver for DeepSeek-V4.1-Flash-1214 GGUF. See [what ran on the 4090](../benchmarks/4090-ds41/REPORT.md) before using it. The complete checkpoint has not run through this driver yet.

## Build and run

Use an isolated working directory. The example assumes this repository is checked out at `app/` and the pinned Maya source at `maya/`. Install CMake, Ninja, NASM, a CUDA development toolkit, liburing-dev, libssl-dev and a C++20 compiler. The target defaults to SM 89. The build extracts [Maya e625ac9](https://github.com/mw00/project-maya/tree/e625ac9a3438a1bc647d616028f574f738eb926e) into the output directory, retaining its license. It does not modify the Maya checkout.

```sh
git clone https://github.com/mw00/project-maya maya
bash app/ds41/build.sh maya ctx
bash app/ds41/test.sh ctx
```

For a local directory `weights/` containing exactly the seven original GGUF files:

```sh
git -C maya checkout --detach e625ac9a3438a1bc647d616028f574f738eb926e
(cd weights && sha256sum -c ../app/benchmarks/4090-ds41/SHA256SUMS)
python3 maya/tools/ds4/pack_gguf.py --model weights --out pack
mkdir -m 700 prefix
ctx/context-ds41 pack 32 150 4096 prefix
```

Arguments: pack directory, CPU threads, host cache budget in decimal GB, maximum context and optional private checkpoint directory. Use one writer per directory and a new directory for each immutable model and execution profile. The backend identity includes filenames, sizes and geometry, not the weight contents. Omit the directory to turn prefix reuse off.

After `READY`, send `GEN 32 id,id,...` on stdin, substituting the input token IDs. The driver emits one `T id` per greedy output, including past EOS, then `DONE`. Send `QUIT` to close. The [prompt generator](../benchmarks/4090-ds41/prompts.py) uses the tokenizer from the pack.

## Ownership and limits

- The driver links the Maya DeepSeek loader, Engram hash/row cache, CPU/GPU routing, placement and CUDA kernels. Active KV stays on device. Context size and free VRAM after allocation determine space for resident experts. `CTX_DS41_RESERVE_MIB` sets additional headroom via the backend's reserve option. `CTX_DS41_PROFILE` selects a read-only routing profile.
- RAM is divided between Engram row payloads, optional two-slot prefix storage plus scratch, and the expert store. This budget excludes runtime buffers, metadata and the OS page cache. The expert reader batches demand reads per slot and dispatches speculative reads one at a time. A failed or unavailable ring falls back to NASM pread64, then the backend reader. These are host reads, not GPU direct storage.
- With checkpoints, the driver serializes the prefix before the final input token through the NASM cache. Hits reload the saved state and recompute logits from the remaining input. A record is limited to 512 MiB including ids and header. A failed checkpoint or invalid restored state terminates the request process. See the [cache format](../docs/cache.md).
