# Q4 expert and KV memory on one card

`context-q4` opens a Qwen4 Ultra pack and a matching PLE GGUF. This is a
separate executable from the [llm.asm checkpoint adapter](../../llm-asm/README.md).
The pack reader, GPU model, CUDA forward pass, route counters and KvElastic
come from [Strata v0.2.30](https://github.com/Niko1221/Strata/tree/v0.2.30/engine/src/q4lite)
([MIT](LICENSE.upstream)). The expert pool, placement policy and handle
handoff live here. No Strata process or server is launched.

## Build and use

Use Linux x86-64, NASM, CMake 3.24+, Ninja, a C++20 compiler, a CUDA toolkit
and an NVIDIA driver with VMM and mapped host memory. Tested with CUDA 12.8
on SM89. Point STRATA at the unpacked version above. From the repository root:

```sh
make benchmark-data
cmake -S experimental/qwen4 -B build/q4 -G Ninja -DSTRATA=/path/to/Strata-0.2.30 \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89 -DQ4LITE_CUDA_ARCH=89
cmake --build build/q4 -j 8 --target context-q4 strata-reference
build/q4/context-q4 --model /path/to/ultra.strata --ple-gguf /path/to/ple8.gguf \
  --prompts build/recorded/qwen4/gate.csv --device 0 --gen 100 \
  --kv int8 --max-ctx 131072 --chunk 1024 --vram-reserve 1536
```

Each input line is a sequence of comma-separated decimal token IDs without
spaces. Use the model tokenizer and include the chat template. For FP16,
use `--kv fp16 --max-ctx 32768 --chunk 4096`. Reserve is in MiB at initial
placement. Make sure the entire expert section can be pinned (23.27 GiB
for the measured model), with additional host memory for PLE and the OS.
A failed allocation terminates the run. Only a single device and one
request at a time are supported.

Each `row` contains the zero-based index, input length, prefill seconds to
first ID, decode IDs/s after the first ID, seconds including engine reset,
then all generated IDs. Generation is greedy for a fixed count, including
past EOS. No tokenizer, model load, network, checkpoint reuse or output
rendering is timed. The pool stays warm between requests. `strata-reference`
builds the same [runner](runner.cpp) with upstream ElasticExperts instead.

## Placement and lifetime

- [Pool](pool.cpp) starts in STRP order. Every expert retains an immutable
  pinned copy. A complete resident slab reads from VRAM; all other slabs
  read from the host. Host-only bytes in the placement report are a subset
  of pinned bytes. Expert inference never pages weights from SSD.
- [NASM](../../src/experts.asm) counts routed picks by placement, halves prior
  heat each epoch and adds the new counts. At a forward boundary (32 calls
  or 256 prior tokens), the pool can swap at most 64 same-size pairs.
  A challenger must exceed the resident score plus one quarter and one.
  Only the promoted weights need copying. Profiles are process local.
- On a KV loan the pool synchronizes, publishes host pointers for entire
  slabs crossing the new boundary, then unmaps the tail and passes physical
  handles to KV. On return it remaps, uploads newly complete slabs and
  publishes their pointers. Surplus chunks above initial capacity are freed.
  `lent` and `returned` count VMM chunks, not tokens or bytes.

The [measurements](../../benchmarks/qwen4/REPORT.md) include the parity
gates, sampled VRAM and a separate forced loan test.
