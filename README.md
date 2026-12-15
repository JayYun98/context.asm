# context.asm

A Linux x86-64 checkpoint cache for inference engines. A saved prefix includes the state needed to continue at that exact position. For a hybrid model this can include recurrent state, convolution history and token metadata alongside attention KV.

The core and peer executable are NASM with Linux syscalls. Link `build/context.o` directly or use the SysV [C ABI](context.h). Python is used for tests. The [llm.asm adapter](llm-asm/README.md) and [UEFI storage module](uefi/README.md) are optional. The implementation has its own record format. It does not speak MoRI, LMCache or Mooncake protocols.

**Status:** local experimental implementation. The GPU engine builds; the end-to-end fixture substitutes host memory for GPU DMA. No GPU output parity or performance claim yet.

## Run

On Linux x86-64, install NASM, GNU binutils, make and Python 3.9+.

```sh
make test
```

This exercises eviction, prefix matching, damaged records, file replacement, readahead and transfer between two static executables over loopback TCP. To build and test the optional engine, supply a local clone of [llm.asm](https://github.com/alesha-pro/llm.asm) containing the pinned commit. The installer uses Git, tar and patch. It writes only to the ignored build directory.

```sh
sh llm-asm/install.sh /path/to/llm.asm
make integration
make -C uefi test
```

The firmware test additionally requires QEMU, OVMF and mtools. It creates disposable disk images. The integration target builds an isolated disk fixture with a fixed test namespace. Never reuse its binary for real models.

## Using the core

```c
#include "context.h"

/* domain is a 32-byte digest of immutable model, codec, engine settings
   and trust domain. Each caller supplies its own valid buffers. */
cc_cache *cache = cc_create(2, 128ULL << 20, domain);
if (cache) {
    cc_bind(cache, private_dir_fd, 8); /* optional write-through files */
    if (cc_put(cache, tokens, prefix_len, state, state_bytes)) {
        /* cc_status(cache) < 0 means RAM only or uncertain durability. */
        cc_result hit = cc_match(cache, next_tokens, next_len, output, capacity);
        if (hit.tokens) {
            /* Validate the engine payload before using it. Resume at hit.tokens. */
        }
    }
    cc_destroy(cache);
}
```

- One owner at a time, including scratch buffers. A cache holds 1–1024 slots. Each record is 85 bytes to 2,147,479,552 bytes. The arena reserves one additional record, metadata and 4 MiB for peer token IDs. Anonymous pages are faulted in on demand. Limit actual memory use according to the host.
- A key is a domain plus 1–1,048,576 exact u32 token IDs. The domain must change when model content, tokenizer, PLE shard, position convention, layer layout, precision, engine behavior or trust boundary changes. Reusing a domain across incompatible states can produce wrong inference.
- `cc_put` copies a nonempty payload and returns one on RAM admission. It replaces an identical key or the least recently used RAM slot. `cc_match` returns the longest whole saved prefix, never a partial recurrent state. Zero tokens means no usable result, including insufficient output space. `cc_tier` after match/export is 0 for miss, 1 for RAM or 2 for file admission. The engine decides whether to leave a final token uncached.
- `cc_bind` accepts a borrowed directory descriptor and 1–1024 slots. Use a private, dedicated local directory per domain, a stable slot count and a single writer. Keep the descriptor open until detach (zero slots) or destruction. Successful puts write through synchronously via a temporary file, file fsync, rename and directory fsync. A crash may leave a temporary file. Check `cc_status` after an admitted put. A negative result is a Linux error; RAM admission stands. Disk slots use linear probing and replace the hash slot when full. Lookups scan headers and IDs, then validate the best candidate before promotion. A damaged candidate falls back to the RAM result or a miss.
- `cc_prefetch` submits a Linux readahead hint for a better file candidate. `cc_schedule` consumes spans in caller order up to a successful hint budget. Header lookup is synchronous. A successful hint does not guarantee residency or latency improvement.
- `cc_export` returns a complete record instead of its payload. `cc_import` validates a complete record and admits it to RAM only. Use `cc_flush` with the exact resident key to persist it (zero on success). The little-endian format is `CTXASM01`, total bytes, token count, payload bytes, 32 domain bytes, digest, reserved zero, u32 IDs, then payload. All scalar header numbers are u64. The [digest](src/record.inc) detects corruption; it is not authentication.

## Peer transport

Use only trusted data and a protected connection. The caller owns peer identity, transport security, deadlines and connection setup. Each connected blocking stream carries one query. The client sends `CTXGET01`, u64 token count, 32 domain bytes and u32 IDs. The server replies with a record or eight zero bytes. `cc_serve` returns 1 on hit. `cc_fetch` validates the returned prefix and admits it to local RAM, returning the prefix length. Both return 0 on miss and -1 on protocol or transport failure.

The static `build/ctx-peer` bridges directories using eight file slots and a 128 MiB record limit. Inherit a dedicated directory on fd 3 and a connected stream on fd 4. Write the binary domain to stdin and close it. For `fetch` and `prefetch`, append little-endian u32 IDs before closing. `serve` answers once, `fetch` also persists the result, and `prefetch` needs only fd 3. Exit 0 means success, 1 miss, 2 error. See [the two-process test](tests/test_context.py) and [engine migration test](tests/test_pipeline.py).

## Scope

This is a bounded snapshot store. Active attention still needs its normal GPU allocation. The implementation has no RDMA, distributed directory, concurrent mutation of a shared arena, transparent OS paging or post-boot NVMe driver. It does not increase the model's maximum context. The upstream MIT notice for the adapter patch is in [LICENSE.upstream](llm-asm/LICENSE.upstream).
