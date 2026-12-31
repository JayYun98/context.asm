# Contributing to context.asm

Start with a failing input or a reproducible workload. For a restore bug, include the model digest, engine revision, sampler settings, prompt shape and the first mismatched token position. Replace sensitive prompts with a small public example. Keep private checkpoints and credentials out of issues and commits.

[Open an issue](https://github.com/JayYun98/context.asm/issues/new) for a reproducible bug or a proposed adapter. For a sensitive report, contact the [maintainer](https://github.com/JayYun98) privately before posting details.

## Find the source

| Area | Entry points |
|---|---|
| C API and storage | [context.h](context.h) and [src/](src/) for whole records, [paged.h](paged.h) and [paged/](paged/) for shared pages |
| Engine adapters | [llm.asm](llm-asm/README.md) and [llama.cpp](llama-cpp/README.md) |
| Clients | [Bindings](bindings/), [ctx](tools/ctx) and [examples](examples/README.md) |
| Verification | [Tests](tests/), [benchmark programs and reports](benchmarks/README.md) |
| Optional experiments | [Qwen4](experimental/qwen4/README.md), [DeepSeek](experimental/deepseek/README.md) and [UEFI](experimental/uefi/README.md) |

## Keep runs local

Put new traces, model files and test stores under `build/`. Use a fresh directory for each run. The [benchmark index](benchmarks/README.md#verify-the-recorded-runs) explains how to replay historical measurements under `build/recorded/`. Keep that directory separate from new measurements.

Stage new files before running `make check-repo`. It rejects tracked files that match `.gitignore`, links to private files and broken Markdown paths or headings. It also checks links to archived measurements against local Git history. In a shallow clone it lists the revisions it could not check.

To share a source snapshot, commit the intended changes, then run:

```sh
make check-repo
mkdir -p build/dist
rev=$(git rev-parse --short HEAD)
git archive --prefix=context.asm/ --output="build/dist/context.asm-$rev.tar.gz" HEAD
```

The archive contains the committed tree. It omits Git history, uncommitted edits and local stores. After extraction, run `make check-native` inside `context.asm/` on Linux x86-64.

## Choose a check

Run these from the repository root. None of these commands needs a model, a GPU or network access.

| Command | Requirements | Coverage |
|---|---|---|
| `make check` | Git with [the archived revision](benchmarks/README.md#verify-the-recorded-runs), Make and Python 3.9+ | Repository layout, documentation links, stored CPU and GPU runs, token comparisons |
| `make check-native` | Linux x86-64, Make, NASM, a C compiler, binutils and Python 3.9+ | Core, C ABI, page store, Python bindings and CLI. Works from a source archive. |
| `make check-v1` | Same Linux tools, GNU coreutils and cc on the system path | Includes check-native plus a relocated install, ABI consumers, migration, corruption checks and offline policy tests. Pair with `make check` in a Git checkout. See the [release checklist](V1.md). |

For a focused change, choose a smaller check below. For instance, `make test-session-report` checks the [restart results](benchmarks/sessions/REPORT.md).

| Command | What it checks |
|---|---|
| `make test` | Cache lookups, eviction, damaged records, asynchronous reads, expert placement, and loopback TCP |
| `make test-paged test-ring` | Page sharing, copy-on-write, fault recovery, device placement and async I/O |
| `make test-python test-rust` | Bindings, CLI, terminal and page format compatibility |
| `make integration-prefix` | After [prefix installation](llm-asm/README.md#opt-in-to-the-serve_prefix-controller), build the pinned Qwen4 engine and test resident, RAM and disk paths with simulated GPU transfers. |
| `make test-index` | Replicated lookup, stale routes, native TCP and a simulated rsocket stream. Included in check-native. |
| `make test-connectors` | [Engine plugin contracts](connectors/README.md) with CPU PyTorch and NumPy |
| `make test-gpu-resume MODEL=build/stories.gguf` | [GPU worker](llama-cpp/README.md#verify-gpu-resume), checkpoint round trip and RNG negative control |
| `make test-cert` | Offline engine receipts and negative cases, no model needed |
| `make test-report` | Recompute the CPU tables, verify every replay group, and check the stored pressure trace offline |
| `make integration-paged` | Pinned llm.asm build, mock GPU and v1 migration |
| `make test-abi` | C11 consumer, ELF dependencies, v1 symbols and a saved record from `d82ed06` |
| `make test-sessions MODEL=build/stories.gguf` | Real session handoff, terminal controls, Ctrl+C, crash recovery and grammar replay with a built adapter |
| `make test-slots MODEL=build/stories.gguf SERVER=/path/to/llama-server` | Kill and restart the server. Check exact slot reuse and 48 IDs |
| `make test-cuda` | Pinned staging buffers, async transfers, pressure and reallocation on a visible NVIDIA GPU |
| `make -C llama-cpp test MODEL=../build/stories.gguf` | CPU generation, prefix validation, process restart, suffix reuse, rejected state and TCP migration |
| `make benchmark-data` then `python3 benchmarks/cpu-v1/summarize.py` | Recheck saved token IDs and TTFT without an engine or model |
| `make integration` | The [llm.asm adapter](llm-asm/README.md) after installation, with simulated GPU transfers |
| `make -C llm-asm test-replay` | Replay the original and corrected Qwen4 GPU ID logs without a GPU |
| `make -C experimental/uefi test` | [Checkpoint storage before boot](experimental/uefi/README.md) in QEMU with OVMF and mtools |

Use the disk fixture from `make integration` only for tests. For real models, [build with a private cache domain](llm-asm/README.md#optional-disk-build).

If you move a [llama-server build](docs/sessions.md#save-a-llama-server-slot), copy the entire server `bin/` directory, including the shared libraries. Pass `SERVER_LIBRARY_PATH="$PWD/build/server/bin"` to `make test-slots` to select those libraries for the server process alone.

If a container blocks `io_uring_setup`, run the [ring test in QEMU](tests/run-paged-io-vm.sh). Use a local Linux amd64 image with GCC, static libc, binutils, Python 3 and `qemu-system-x86_64`. The script starts a guest with no network and reads a Linux x86-64 kernel from `PC_IO_KERNEL` or `build/io-vm/vmlinuz-virt`.

```sh
PC_IO_IMAGE=your-local-image PC_IO_KERNEL=/path/to/bzImage tests/run-paged-io-vm.sh
```

## Changes to an adapter

Show a cold control and a real hit. Compare the entire generated ID sequence under the same execution profile. Include the number of positions the engine actually restored. A cold fallback can reproduce the output while hiding a failed restore.

Describe changes to [ABI 1](docs/cache.md#abi-1), saved records or the [page catalog](docs/paged.md#storage-format-and-recovery). Link the relevant test and list any hardware paths you could not run. See the [adapter checks](docs/certification.md) for the inputs and the [benchmark index](benchmarks/README.md) for comparable runs.
