# Stop a generation and check the next token

Use a small CPU model to compare two independent runs. One worker generates 128 IDs without saving. Two other workers split that job at token 53. We compare token IDs because joining decoded text can hide a difference at the split.

## Save a session

Use Linux x86-64. [Build the adapter and download Stories15M](../llama-cpp/README.md#build), then run from the repository root in the same shell. See the [Docker launcher](../llama-cpp/README.md#reuse-a-build-with-docker) for the equivalent session commands on a Mac.

```sh
CTX_SESSIONS=$(mktemp -d "$PWD/build/story.XXXXXX")
export CTX_SESSIONS
tools/ctx run build/stories.gguf --session story --prompt 'Once upon a time,' \
  --seed 321 --temperature 0.95 --repeat 1.08 --tokens 53 > "$CTX_SESSIONS/first.json"
tools/ctx snapshot story before
tools/ctx resume story --model build/stories.gguf --tokens 75 > "$CTX_SESSIONS/next.json"
tools/ctx sessions --once
```

Expect a snapshot named `before` at 53 and a writable session named `story` at 128. Each invocation starts a new worker. Keep the same GGUF and engine build. The directory contains plaintext token history, state and the JSON files you save here.

## Compare the token IDs

Use the output files from the previous step or the [session walkthrough](../docs/inside/sessions.md#try-it-with-llamacpp). The control uses the same prompt, seed and sampling settings. It never saves a checkpoint.

```sh
tools/ctx run build/stories.gguf --session control --prompt 'Once upon a time,' \
  --seed 321 --temperature 0.95 --repeat 1.08 --tokens 128 --no-save > "$CTX_SESSIONS/full.json"
python3 - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["CTX_SESSIONS"])
first, rest, full = (json.loads((root / name).read_text())
                     for name in ("first.json", "next.json", "full.json"))
assert rest["from"] == len(first["ids"]) == 53
assert rest["restored"] == first["prompt_tokens"] + 52
assert len(full["ids"]) == 128 and first["ids"] + rest["ids"] == full["ids"]
print("128/128 IDs match. First ID after restart:", rest["ids"][0])
PY
```

Our Stories15M run printed `128/128 IDs match. First ID after restart: 16823`. Compare against your own control. A different build can choose different IDs.

Why add 52? The worker emitted token 53 but still has to feed it back into the model. It restored six prompt positions and 52 generated positions in this run. It consumes the pending ID once, then samples token 54.

## Branch without changing the original

```sh
tools/ctx branch before alternate
tools/ctx resume alternate --model build/stories.gguf --tokens 75
tools/ctx diff before alternate
```

The snapshot stays at 53. Both writable sessions now have 128 tokens. The fork starts with the same sampler state, so expect the same continuation. [Move it to another store](../docs/sessions.md#move-a-session) or [restore the branch to its snapshot](../docs/sessions.md#work-with-branches).

## Troubleshooting

| Symptom | What to do |
|---|---|
| Missing `ctx-llama` or `libcontext-paged.so.1` | Run `make -C llama-cpp` after the [pinned checkout](../llama-cpp/README.md#build). The default `make` target builds the core only. |
| `session name exists` | Resume the saved name or start the example with a fresh directory. Use `tools/ctx list` to see the current store. |
| `use an owned, private session directory (0700)` | Create the directory as your own user with `mktemp -d`. Keep the same `CTX_SESSIONS` value across shells. |
| A snapshot refuses to resume | Create a writable branch from the snapshot. |
| The worker rejects a saved state | Return to the original GGUF and engine build. To change settings, start a new session. |

## Try the cache without a model

On Linux x86-64, install GNU Make, NASM, GNU binutils, and Python 3.9 or later. Run the [demo](prefix.py) from the repository root:

```sh
make -s demo
```

![Terminal output. The first request misses. A new suffix reuses four tokens from RAM. A fresh cache restores four from a file. Changing the fourth token causes a miss.](../docs/assets/prefix-demo.svg)

The demo saves a sample checkpoint for `11 22 33 44` in a temporary directory. Change the fifth token and only one token needs processing. Open a fresh cache and the same checkpoint loads from disk.

Change `44` to `99` and the first three tokens still match. The cache returns a miss because it has no saved state at token three.
