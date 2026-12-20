# Check an engine adapter

A passing run must reuse a real checkpoint **and** reproduce every generated token ID. A correct response from a cold fallback does not count as a hit.

## Run the gate

Build [the CPU driver](../llama-cpp/README.md) and `make paged` on Linux x86-64. Start with a model small enough for 128 MiB sequence records and prompts that span several 64 KiB pages. Use a new output name for each run.

```sh
tools/ctx certify build/ctx-llama build/stories.gguf --report build/stories.json
tools/ctx check build/stories.json
```

The driver runs greedy decoding for 64 steps by default. `--steps` accepts 2 to 256. The reference driver defaults to an exact prompt. To test prefix extension run again with `--boundary chunk32` and a different report name. Compare each profile with its **own** cache-off run. Microbatch boundaries can change the logits. The verifier can still read historical `suffix` results. The current driver does not produce new ones.

The [gate](../tools/ctx_cert.py) launches a new process for each row below. The [fixed inputs](../tools/ctx_workload.py) are unrelated prompts A and B plus X, an extension of A.

| Run | Input | Required evidence |
|---|---|---|
| off | A B A X | No captures. The two A streams agree. |
| v1 | A B A A | Two cold saves, a file hit, a RAM hit. |
| paged | A B A A X | Two cold saves, two RAM hits. X reuses A unless the engine requires an exact prompt. |
| restart, extension_restart | A, then X | New processes restore each target from file. |
| file_only | A A | No retained RAM. Both reads come from file. |
| mixed | A A | One RAM page. First read from file, second from RAM and file. |
| prefetch | B A | Submit A during B. A must use the prefetched prefix. |
| peer | A | Send A over loopback TCP. Flush the received v1 record and reopen. |
| converted | A | Export the receiving store to v1, then reopen it. |
| repair, after_repair | A A, then A | Corrupt an occupied extent. Require a detected rejection, a cold rebuild, a RAM hit and a fresh file hit. |

The report records prompt, binary and model hashes, the selected boundary, raw generated IDs, text, source, counters and times. `ctx check` validates those observations offline. It checks output length and order, exact IDs, restored byte counts, prefix boundaries, counters, capacity and the decode denominator. It cannot authenticate a report or prove which libraries an executable loaded. Retain the binary and its runtime if you need to reproduce timing.

## Connect another runner

Accept the same arguments and optional flags as [ctx-llama](../llama-cpp/README.md#read-a-response). Read one prompt per line. Print exactly one JSON object per request, with logs on stderr. Disable all checkpoint paths when the directory is `-`. Use a fixed tokenizer, greedy selection and an explicit prefill recipe. Publish one complete state per chosen key, including every state component your engine needs.

Match the [response fields](../llama-cpp/main.cpp) and [cache counters](../llama-cpp/driver.cpp). The fixture uses the same domain across its v1 and paged directories. The directory, page format and record size must be compatible with the [test client](../tools/ctx_cert.py). The fixture expects distinct A and B keys and enough RAM for each full record on the prefetch path. A model that cannot exercise these cases needs a different fixture.

## Evidence by engine

- **llama.cpp:** the [six local runs](../benchmarks/p21-p28/REPORT.md#prefix-extension) cover exact prompts and aligned prefix reuse on attention, recurrent and hybrid models. Run `make test-cert` with Python 3.9+ and [local Git history](../benchmarks/README.md#verify-the-recorded-runs) to recheck them and the negative cases.
- **llm.asm:** [the Qwen4 overlay](../llm-asm/README.md#use-the-page-store) uses a binary protocol. `make integration-paged` builds the pinned engine and tests a simulated GPU, including migration through v1. `make -C llm-asm test-replay` rechecks historical 4090 IDs. Neither is a new live GPU run.
- **Metal:** [the device test](../tests/metal/README.md) verifies private-buffer transfers and a CPU restart. The [receipt](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p21-p28/metal.json) records byte counts and generated IDs.
