# Why four matching tokens can be a hit and three a miss

A model reads `11 22 33 44 55`. We save its state after `44`. The next request ends in `66`. Can the engine skip work? Yes: it can start with the fifth token.

Now the request is `11 22 33 99 66`. The first three tokens still match. Yet the lookup misses. We saved a state **after four tokens**. We never saved one after three. A recurrent layer may have already folded token four into a single running state. Slicing bytes off the end cannot undo that operation.

## Try it without a model

Use Linux x86-64 with NASM, GNU binutils, GNU Make and Python 3.9+. The [demo](../../examples/prefix.py) uses a string in place of a tensor buffer and a temporary directory for storage.

```sh
git clone https://github.com/JayYun98/context.asm.git
cd context.asm
make
make -s demo
```

![A different suffix hits RAM. A new cache finds the record on disk. A changed fourth token misses.](../assets/prefix-demo.svg)

Look at the third row. The first cache has already been destroyed. A second handle binds the same directory, finds the saved record and returns four positions. No server holds the state between calls. This is the SQLite analogy: the application links the storage library and owns the files.

## How the core chooses a record

The model adapter supplies three things: a 32-byte compatibility domain, a sequence of unsigned 32-bit token IDs and an opaque payload. Use a distinct domain whenever the weights, tokenizer, model state layout, engine build or execution settings would make an old payload unsafe to consume.

In the whole-record store, [`find_ram`](../../src/context.asm) scans a bounded set of slots. It skips candidates longer than the request and candidates no longer than the best match. For the rest, `repe cmpsd` compares the actual token IDs. If the best RAM record falls short, [`resolve`](../../src/storage.inc) looks for a longer record in the bound directory. It validates the candidate before admitting it. A damaged file can leave the shorter RAM match usable.

The library returns the number of tokens covered and the size of the payload. The adapter checks the payload's meaning before it resumes. If it needs logits for the precise input, it can require a full key with `cc_borrow_exact`.

## A complete C example

The same lookup works without the Python demo. Use a C compiler from the checkout where you ran `make`. The fixed domain below is for synthetic data only.

```c
#include "context.h"
#include <stdio.h>

int main(void) {
    const uint8_t domain[32] = {1};  /* Demo only. */
    const uint32_t prefix[] = {11, 22, 33, 44};
    const uint32_t prompt[] = {11, 22, 33, 44, 66};
    const char state[] = "engine state at position 4";
    char out[sizeof state];

    cc_cache *cache = cc_create(2, 4096, domain);
    if (!cache) return 1;
    if (!cc_put(cache, prefix, 4, state, sizeof state)) {
        cc_destroy(cache);
        return 1;
    }
    cc_result hit = cc_match(cache, prompt, 5, out, sizeof out);
    cc_destroy(cache);
    if (hit.tokens != 4 || hit.bytes != sizeof state) return 1;
    puts(out);
    return 0;
}
```

Save as `build/example.c`, then run:

```sh
cc -I. build/example.c build/libcontext.a -o build/example
build/example
```

Expect `engine state at position 4`.

`cc_match` copies the payload, so the example can destroy the cache before using its output. With `cc_borrow`, the pointer belongs to the cache. Consume the data before the next operation that can invalidate it. In the other direction, `cc_capture` lets the engine write directly into scratch space. A short write leaves the new record unpublished.

## What survives the process

A successful `cc_put` means admission to RAM. When slots fill, the core replaces the least recently used entry. For persistence, call `cc_bind` on a private directory first and check `cc_status` after saving. The [file writer](../../src/storage.inc) syncs the temporary file, renames it and syncs the directory. An error can leave a successful RAM entry without a confirmed durable copy.

The [C ABI](../../context.h) and [record format](../cache.md#record-format-1) have separate version numbers. A `CTXASM01` export includes an 80-byte header, the IDs and the opaque bytes. The integrity check detects accidental damage. A compatible reader and a trusted writer are still required.

The base library uses direct Linux syscalls. With NASM 2.16.01 and GNU ld 2.42, its `.text` measured 4,167 bytes and the shared object occupied 23,640 bytes. The optional page store, CLI and engine adapters are separate. To inspect your build:

```sh
size -A build/libcontext.so.1
readelf -d build/libcontext.so.1
make test-abi
```

Look for the size of `.text` and the absence of `NEEDED` entries. The [ABI checks](../../tests/test_format.py) also open a record produced by an older revision.

---

[All articles](../README.md#how-it-works) · [Next: Hierarchical memory](tiers.md)
