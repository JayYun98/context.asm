# Why the last token has to wait

We stopped Stories15M in the middle of a sentence. The first worker had printed “Lily asked her”. The new worker continued with “ mom,”. The word boundary made the output look plausible. To check the restore, we compared all 128 token IDs with a run that never stopped.

The subtle part was token 53. The user had already seen it. The model still needed to consume it.

## Two counts for one sentence

A decoder evaluates positions to produce logits, then samples the next ID. That new ID goes to the client immediately. It enters the model on the **next** decode step.

Our prompt occupied six positions. After 53 generated IDs the worker had evaluated six prompt tokens plus 52 generated tokens. The next response therefore reported two different counts:

```text
from       53    generated IDs already emitted
restored   58    6 prompt positions + 52 generated positions
pending     1    ID 53, already visible to the user
```

The [decode loop](../../llama-cpp/session.cpp) consumes the pending ID once, then samples ID 54. Skipping the pending ID loses a position. Feeding it twice changes the sequence. The worker checks the restored position before it continues.

## Try it with llama.cpp

[Build the CPU worker and download Stories15M](../../llama-cpp/README.md#build). Run in the repository root in one shell. The two JSON files hold the two segments. The snapshot named `before` pins the split point.

```sh
CTX_SESSIONS=$(mktemp -d "$PWD/build/story.XXXXXX")
export CTX_SESSIONS
tools/ctx run build/stories.gguf --session story --prompt 'Once upon a time,' \
  --seed 321 --temperature 0.95 --repeat 1.08 --tokens 53 > "$CTX_SESSIONS/first.json"
tools/ctx snapshot story before
tools/ctx resume story --model build/stories.gguf --tokens 75 > "$CTX_SESSIONS/next.json"
tools/ctx sessions --once
```

```text
context.asm   Sessions    2

   Name                                   State      Tokens    MiB    Head
>  before                                 snapshot       53    0.4    ab25b2a1
   story                                  paused        128    0.9    fa0fd513
```

Open `$CTX_SESSIONS/next.json`. Its `ids` field contains just the new segment. [Run the uninterrupted control](../../examples/README.md#compare-the-token-ids) to compare both segments with your own build.

## Why the seed alone is insufficient

A seed starts the random number generator at its initial position. After 53 samples the generator has advanced. The worker saves its current state and the sampling settings. It also records the emitted IDs, which it feeds through the grammar and repetition samplers on restore. That reconstructs their history without evaluating those tokens through the model again.

The worker requires a compatible model and runtime. An idle [llama-server slot](../sessions.md#save-a-llama-server-slot) is a different object. It retains an evaluated prefix, while the next request provides the sampler.

## A snapshot is a name for an immutable generation

The [session store](../../bindings/python/context_asm/sessions.py) gives each writer a lease on a name. It writes a replacement under a spare native key before publishing the new mapping in `heads.json`. A snapshot keeps a read-only reference to the previous generation. A branch can advance independently:

```sh
tools/ctx branch before alternate
tools/ctx resume alternate --model build/stories.gguf --tokens 75
tools/ctx diff before alternate
tools/ctx rollback alternate before
```

Rollback moves the writable name back to a compatible snapshot. Deleting a name leaves other names valid. The store can reuse unreferenced space on later writes.

## A pause and a crash have different boundaries

Ctrl+C asks the [controller](../../bindings/python/context_asm/decode.py) to finish one token and save. A hard kill cannot run that code. Add `--every 64` on each invocation to publish periodic recovery points. If a client streamed past the last durable point, it must discard that tail before appending the resumed output.

The [lifecycle tests](https://github.com/JayYun98/context.asm/blob/ce926a2179e599ab393396ca5730c9d0c860ae46/benchmarks/p29-p37/results/lifecycle.jsonl) exercised both paths. The interrupted run stopped at 21; the killed worker recovered a committed point at 19. Both matched their own 384-ID controls. Those stop positions depend on scheduling.

See the [session reference](../sessions.md) for the Python API, private directory permissions, name limits and handoff commands.

---

[Previous: Async I/O and transport](transport.md) · [All articles](../README.md#how-it-works) · [Next: Engine integrations](engines.md)
