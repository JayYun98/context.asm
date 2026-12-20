# CPU checkpoint replay · 2026-12-18 KST

**38 restored requests, 2,432 / 2,432 greedy IDs matched.** A Transformer and a recurrent decoder both resumed with the same [llama.cpp adapter](../../llama-cpp/checkpoint.cpp). The comparison is against the same model with the cache disabled and the prompt processed in a single batch.

## Time to first token

Milliseconds, median [min, max] over five A requests in each column. See [Stories15M raw IDs](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/cpu-v1/stories.json) and [Mamba raw IDs](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/cpu-v1/mamba.json).

| Model | Off | RAM | File | First request after restart |
|---|---:|---:|---:|---:|
| Stories15M Q8_0 | 82.762 [82.527, 127.351] | 2.021 [1.956, 2.031] | 3.239 [2.410, 3.709] | 17.377 [13.020, 20.378] |
| Mamba 130M F16 | 897.205 [874.650, 1183.153] | 12.324 [11.785, 16.219] | 12.734 [12.381, 13.182] | 26.530 [26.196, 26.885] |

The timer starts after model loading, model hashing and tokenization. It includes the sequence reset, lookup, validation, state import, remaining prefill, any synchronous save and first greedy selection. A restart includes first-use inference costs in a new process. It excludes launching that process and loading the model. Linux can serve files from the page cache. These are not cold NVMe measurements or native GPU timings.

| A | Prompt | Restored | Evaluated | Serialized state |
|---|---:|---:|---:|---:|
| Stories15M | 142 | 141 | 1 | 976,460 bytes |
| Mamba | 135 | 134 | 1 | 2,802,268 bytes |

## Protocol

- Implementation: `5bc1687`, llama.cpp `4fd791031e645eb8627aeac5fcc720a0826fe276`. Local Linux/amd64 Docker under Rosetta on Apple silicon. Ubuntu 24.04.5, GCC 13.3, NASM 2.16.01, CPU release build, one thread, 512 context positions, 1 RAM slot, 8 files, 128 MiB limit per record.
- [The exact prompts and checks](../../llama-cpp/test_restart.py) use fixed 64-step greedy generation. Run A then five B, A, A cycles, once without caching and once with caching. The first A and B seed the files. B displaces A from RAM, the middle A loads its file, and the last A hits RAM. The off column uses the middle A of each cycle. Start five more fresh processes against the same directory for A.
- Each model has 14 hits in the warm process (including four B hits) and five fresh-process hits. Compare all IDs and text against the corresponding uncached prompt. A context restart is a new process, not just a cleared memory object. No sampling or early EOS stop.
- Additional correctness checks, outside the table: extend A with a new suffix, request the longer and shorter prefixes in new processes, change domain, inject checksum and engine failures, and migrate state between two directories with `ctx-peer` over loopback TCP. Delete the source before generating from the destination. For ordinary KV, removing the first position while keeping the last must prevent both capture and restore. The Mamba test uses recurrent memory.

## Reproduce

Inspect both saved runs from a [Git checkout with history](../README.md#verify-the-recorded-runs):

```sh
make benchmark-data
python3 benchmarks/cpu-v1/summarize.py
```

[Build the adapter and fetch Stories15M](../../llama-cpp/README.md) first. From the project root:

```sh
curl -fL 'https://huggingface.co/Felladrin/gguf-mamba-130m-hf/resolve/83ef2222e1a0437d26bda213537afc195a53b3ad/mamba-130m-hf.F16.gguf' -o build/mamba.gguf
echo '273eb6ebe11a68649e1168455cbdf28533674dddc36223f3b3ef8e369e2d713c  build/mamba.gguf' | sha256sum -c -

make test test-abi
make -C llama-cpp test MODEL=../build/stories.gguf
make -C llama-cpp test MODEL=../build/mamba.gguf
python3 llama-cpp/test_restart.py ./build/ctx-llama build/stories.gguf --report build/stories.json
python3 llama-cpp/test_restart.py ./build/ctx-llama build/mamba.gguf --report build/mamba.json
python3 benchmarks/cpu-v1/summarize.py build/stories.json build/mamba.json
```

A deliberate wrong-magic test prints a llama.cpp load error and must continue with the correct cold output. The Mamba Q8_0 conversion initially tried had an incompatible 48-element row for a 32-element block format. Only the pinned F16 checkpoint above was measured.

## Impact on existing flows

An unmodified `d82ed06` record was read and re-exported byte for byte. Both installed static and shared C consumers passed; the shared library has no ELF `NEEDED` entries. The existing cache, async, TCP and expert tests passed. The new entry points share the original on-disk envelope.

The [llm.asm tests](../../llm-asm/README.md#verification-limits) run the actual overlay with simulated GPU transfers. Fresh-process state and complete mock responses match independent uncached runs. Separate checks replay previously recorded RTX 4090 token IDs, including the known failing baseline. No new GPU run, physical inter-host transfer or comparison against other caching products was performed.
