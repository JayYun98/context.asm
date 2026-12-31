# Pause a generation

Use [the pinned CPU build](../llama-cpp/README.md#build) on Linux x86-64. The example uses a single GGUF, one worker per active session and Python 3.9+. The library needs no service. The optional decoder starts a process to load the model each time. The [Docker launcher](../llama-cpp/README.md#reuse-a-build-with-docker) can run the same commands on a Mac.

## Start and resume

```sh
export CTX_SESSIONS="$PWD/build/my-sessions"
tools/ctx run build/stories.gguf --session notes --prompt 'A paper boat' \
  --temperature 0.95 --seed 321 --repeat 1.08 --tokens 53 --every 16 --stream
tools/ctx resume notes --model build/stories.gguf --tokens 75
```

The second command produces **75 new IDs**. Standard output is one JSON object per invocation. `ids` and `text` describe the new segment. `from` counts IDs already emitted. `restored` counts sequence positions recovered, including the prompt. `--stream` writes pieces to standard error.

- Press Ctrl+C or run `tools/ctx suspend notes` while decoding. The worker finishes one token, saves it and exits. The suspend command requests a stop. Wait for the worker to return or for the panel to show the paused session.
- With `--every 16`, each sixteenth generated token publishes a recovery point. Set this on each invocation where you want it. A hard crash recovers the last published point. A client that streams output must discard any later uncommitted pieces before appending resumed output.
- `--tokens` is a fixed count, including end-of-generation IDs. Choose `--context` for the prompt and all future segments at creation time. The default is 512 positions. The worker does not slide the context.
- `--temperature 0` selects greedy decoding. Positive temperatures use top-k sampling, default 40. `--repeat` acts on up to 64 generated IDs. `--grammar rules.gbnf` uses the `root` rule. Resume takes the saved settings. Use the same GGUF and engine libraries.

The saved sequence stops **one ID behind** the visible text. The last emitted ID is pending. Both continuous and resumed decoding consume that ID once to compute the next logits. The checkpoint holds the engine state, prompt and generated IDs, sampling settings and the random generator state. The worker replays generated IDs through the grammar and repetition samplers without evaluating those IDs in the model again. This path has one sequence and no speculative draft.

## Check a store before recovery

Run `ctx verify-sessions --store DIR` or `Sessions(directory).verify()` with a
private local store. No model is needed. A shared catalog lock holds publication
until the scan finishes. The scan checks the head checksum, domain, page data,
logical digest, envelope and reference metadata. Aliases share a single read.
The JSON result counts names (`heads`), `snapshots`, distinct published
`generations` and `unreferenced` native records. Unreferenced data is not
verified and does not imply corruption. The scan cannot certify token parity.

A new store publishes an empty index before writing its first generation.
An interruption at that point is retryable. If the page directory exists
but the index is missing (including an older interrupted first save), or
published heads lack their catalog or data file, writes stop. Do not remove
more files to reset the store. Stop writers, preserve the directory and
restore `heads.json` and `pages/` from the same offline backup into a
separate private directory. Verify it before resuming. For a clean start
choose a new directory. A missing or damaged store returns a nonzero exit.

## Work with branches

```sh
tools/ctx snapshot notes start
tools/ctx branch start variant
tools/ctx checkout variant
tools/ctx resume --model build/stories.gguf --tokens 16
tools/ctx diff start variant
tools/ctx rollback variant start
tools/ctx delete variant
tools/ctx list
```

A snapshot is read-only. A branch starts at the same saved generation and keeps its own head. A deterministic branch with the same sampler produces the same continuation. Rollback replaces the target head with a compatible snapshot. Delete forgets a name, not the other names or the bytes of unreferenced records. Space is recycled on later publication.

Run `tools/ctx sessions` for a live view. Move with `j` and `k`, press Enter to select the default resume target, `p` to pause, `s` to snapshot the latest committed state, `b` to branch or `q` to exit. `*` marks the selected session. `--once` prints the table without opening a terminal. The head column shows the first eight digits of the logical checkpoint digest.

## Move a session

```sh
tools/ctx handoff notes --local build/other
tools/ctx handoff notes --local build/other --as copy --base notes
tools/ctx resume copy --store build/other --model build/stories.gguf --tokens 8
```

Use `--to user@host --dest-store /private/path` instead of `--local build/other` to run `ctx receive` over SSH. Install `ctx` on that host and use an authenticated, trusted peer. No listener runs in the background. The model and runtime are separate from the transfer. To continue there, install the same model and runtime and run `ctx resume` on the destination.

A running source pauses at its next token. The sender checks the writer's final receipt under the session lock. The receiver asks for distinct 16 KiB pages it cannot find in the specified base. It checks each SHA-256 and the complete logical record before publishing a name. Repeating a successful transfer to the same head sends no page bodies. A conflicting destination fails. Use `--as NEW` to keep both versions.

By default both stores keep a paused session. With `--move` the sender deletes its head only after it receives the destination name and digest and the receiver exits successfully. A dropped connection can leave two copies. Retry the same handoff before resuming. This is a coordinated stop and copy, with no automatic scheduling or failover.

## Use the Python SDK

Run with `PYTHONPATH=bindings/python` from the repository root after building the adapter.

```python
from context_asm.decode import generate
from context_asm.sessions import Sessions

store = Sessions("build/python-sessions")
model = "build/stories.gguf"
left = generate(store, "draft", model, prompt="A paper boat", seed=321,
                temperature=0.95, steps=53)
store.snapshot("draft", "saved")
right = generate(store, "draft", model, steps=75)
print(right["restored"], left["ids"] + right["ids"])
```

Pass `on_token(position, token_id, piece_bytes)` for streaming and a `stop()` callback for a cooperative pause. An omitted prompt resumes. Explicit sampler overrides on resume fail. `CTX_LLAMA` selects the worker and `CONTEXT_ASM_LIB` selects the native shared library.

## Save a llama-server slot

Use the [pinned llama.cpp checkout](../llama-cpp/README.md#build). Build the server in a separate directory with the common library and server enabled. Pass an **absolute** model path. Create a directory owned by the current user with permissions 0700. Keep this directory separate from the session store.

```sh
mkdir -m 700 build/slots
model="$PWD/build/stories.gguf"
build/server/bin/llama-server --host 127.0.0.1 --port 8080 -np 1 -c 512 -t 1 \
  --slot-save-path "$PWD/build/slots" -m "$model"
```

In a second terminal, fill slot 0. Wait for the request to finish before each slot operation.

```sh
model="$PWD/build/stories.gguf"
curl -sS http://127.0.0.1:8080/completion -H 'Content-Type: application/json' \
  -d '{"id_slot":0,"prompt":"Once upon a time","cache_prompt":true,"n_predict":17,"temperature":0}'
tools/ctx slot-save demo --model "$model" --slot-dir build/slots --store build/server-sessions
# Stop and restart llama-server with the same arguments.
tools/ctx slot-restore demo --model "$model" --slot-dir build/slots --store build/server-sessions
```

The SDK equivalent is `Slots(store, directory, model, port=8080, slot=0)` from `context_asm.server`. It preserves the whole slot file. Both operations verify the server's token and byte counts. Set `--config` to the same identifier for extra settings that `/props` does not describe, such as adapter and draft weights. Use an isolated local server without concurrent slot mutations.

A slot caches an evaluated prefix. Send the matching input IDs, including the last sampled ID, with `cache_prompt` enabled on the next request. The server owns the sampling settings of that request. Use `ctx resume` when you need the exact RNG continuation. The [restart test](../tests/slot_restart.py) sends token IDs to avoid retokenizing the join.

## Storage and recovery

Each private session directory holds up to 64 names. The library writes an immutable generation into the existing [paged store](paged.md) before it publishes the checksummed `heads.json` by rename and directory sync. One spare native key keeps the previous head intact during replacement. A crash before publication can leave an unreferenced generation. The next writer can reuse its key. Writers use one advisory lock per name and serialize catalog updates. Keep a store on a local filesystem with working locks and directory sync.

A logical record holds the engine bytes, canonical JSON metadata, a little-endian 32-bit metadata size and `CTXSES01`. The envelope and the native header must fit 256 MiB. Metadata is limited to 1 MiB. The directory contains token history and model state in plaintext. Keep it private and use checkpoints from trusted sources.

When engine data grows, the writer searches for full 16 KiB pages that shifted. It groups reusable whole pages, then short gaps, then their logical offsets and a `CTXMAP01` trailer. The native store shares identical page bodies. The reader reverses the mapping and verifies the logical SHA-256 before passing bytes to the engine. The offset search is bounded. If it finds no shifted matches, the writer keeps the original layout. This changes neither the C ABI's portable record nor the native page catalog.

`dirty_pages` counts physical positions edited relative to the parent. Another position can already contain identical data. `written_bytes` counts new page bodies after native deduplication. It excludes the catalog, session index, sync operations and filesystem amplification. The engine still serializes a complete state on capture.
