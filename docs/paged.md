# Page store

Use the [C API](../paged.h) when multiple sessions share state, a restart must restore a checkpoint, or RAM holds only part of a record. The [base library](cache.md) remains a smaller option for whole records. Both expose the Linux x86-64 LP64 ABI and exchange the same `CTXASM01` records over files or connected sockets. An engine still has to interpret and validate its own state.

## Build and install

The optional store uses NASM, a C11 compiler, Linux headers and GNU binutils. Its archive includes the NASM core. Link **one** library, `-lcontext-paged` or `-lcontext`. The page library uses Linux syscalls directly and has no shared library dependencies. Python 3.9+ runs the tools and Python binding. The Rust crate uses the standard library and links the archive.

```sh
make paged
make test-paged test-python
make test-rust
make install-tools PREFIX="$HOME/.local"
```

`make install-paged` installs only the headers and libraries. `install-tools` adds `bin/ctx` and private modules below `lib/context-asm`. Both accept `DESTDIR`. Without installation, use `tools/ctx` from this checkout.

## Create a branch

The example changes two bytes across a page boundary. The third page stays shared. Edits use byte offsets, so the caller must know how its model serializes state. Supply a 32-byte domain that binds the weights, tokenizer, engine build, layout and trust boundary. The example uses a placeholder domain for synthetic data.

```python
from context_asm import Cache, Config

opts = Config(slots=4, page_bytes=4096, record_limit=32768,
              ram_bytes=4096, storage_bytes=65536)
domain = bytes(range(32))
original = b"a" * 4096 + b"b" * 4096 + b"c" * 4096
with Cache(domain, "build/branch-test", opts) as db:
    db.put([11, 22], original)
    db.fork([11, 22], [11, 22, 33], len(original), [(4095, b"XY")])
    assert db.metrics()["unique_pages"] == 5

with Cache.inspect("build/branch-test") as db:
    assert db.match([11, 22], exact=True).payload == original
    hit = db.match([11, 22, 33, 44])
    assert hit.tokens == 3 and hit.payload[4094:4098] == b"aXYb"
    assert db.match([11, 22, 33, 44], exact=True) is None
```

The [real model fork test](../benchmarks/prompts/REPORT.md#can-a-child-survive-eviction-of-its-parent) compares page changes, evicts the parent in a one-slot store, then verifies the child in a fresh llama.cpp process.

Run with `PYTHONPATH=bindings/python python3` after `make paged`. Python returns owned bytes. Set `CONTEXT_ASM_LIB` to an explicit shared library path to override the local build.

A Rust client can read the same directory. Add `context-asm = { path = "bindings/rust" }` to the dependencies of a crate at the repository root, or adjust the path relative to its manifest. Set `CONTEXT_ASM_LIBDIR` for an installed archive.

```rust
use context_asm::Cache;

fn main() -> std::io::Result<()> {
    let mut db = Cache::inspect("build/branch-test")?;
    let hit = db.lookup_exact(&[11, 22, 33])?.unwrap();
    assert_eq!(&hit.payload[4094..4098], b"aXYb");
    Ok(())
}
```

`Cache::open` takes an existing directory, a domain and a `Config`. `Cache::new` keeps state in memory. Rust borrows data until the next mutable operation. Keep a cache on its owning thread. See the [Python](../tests/test_bindings.py) and [Rust](../bindings/rust/tests/interop.rs) clients for exports, prefetch and socket transfer.

## Use the C ABI

Call `cc_create_paged` with `cc_options` and a domain. The cache copies both. Use `cc_destroy` on every exit. See the [disk test](../tests/test_paged_disk.c) for a complete example.

`libcontext-paged.so.1` exports the [base ABI](cache.md#abi-1) and the
page store extension. Both `cc_abi_version()` and `cc_paged_abi_version()`
return 1. New functions can appear within ABI 1. Removing a function or
changing its contract or a public struct layout requires a new ABI version
and SONAME.

The [C consumer](../tests/test_paged_abi.c) checks struct sizes, alignment,
field widths and offsets at compile time. It writes two keys in one generation,
reopens the catalog without retained RAM and checks both payloads. The
[ELF check](../tests/test_paged_format.py) verifies the SONAME and required
v1 symbols even if a declaration disappears from the headers.

```sh
make paged
cc -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged_abi.c -Lbuild -lcontext-paged -o build/test-paged-abi
LD_LIBRARY_PATH=build build/test-paged-abi
PYTHONPATH=bindings/python python3 -B tests/test_paged_format.py -v
```

| Call | Contract |
|---|---|
| `cc_bind(c, dirfd, slots)` | Bind an empty handle before the first write. The store opens its own directory descriptor and holds an exclusive, nonblocking lock. `slots` must match the configuration. Check the return and `cc_status`. Passing zero slots drains pending I/O and clears the cache. |
| `cc_capture`, `cc_put` | Publish a complete key. A put consumes the input one page at a time; a capture stages the writer result until the returned length matches. An attached store writes through to a new catalog generation. Read `cc_status` after admission. Zero RAM is valid with a file store. |
| `cc_put_many` | Publish 1–128 distinct complete keys in one generation on a writable, bound handle. Keep every key and payload immutable until return. See [group writes](#group-writes). |
| `cc_key_size` | Find an exact committed key without loading its payload or changing its recency. Returns the byte count, zero for absent or a negative errno. Does not include a staged import or check the page data. |
| `cc_match` | Copy the longest complete prefix to the caller. A contiguous hit without a device needs one copy when all pages are resident or all are cold and fit in free RAM. A miss, rejected page or short output leaves the destination untouched. |
| `cc_borrow`, `cc_borrow_exact` | Return one read-only view. A contiguous run already in RAM can be borrowed directly. A fully cold contiguous run can fill free RAM frames after a restart; every page must pass validation before admission. With a registered device or an ineligible layout, lookup assembles a buffer. The first call finds the longest saved token prefix. The second requires the full key. Consume the view before another operation. `cc_tier`, `cc_status` and `cc_metrics_read` preserve it. |
| `cc_fork` | Branch from an exact saved key. Changes must be ordered, disjoint and inside the new length. Growth fills with zeros. The target may equal the source. Branches own their references, so eviction of the parent cannot remove the child. |
| `cc_capture_regions` | Extend an exact parent key. Supply only the new bytes for append-only regions and the complete replacement for mutable regions. See [incremental capture](#incremental-capture). |
| `cc_submit`, `cc_submit_exact` | Return 1 when a read starts. Return 0 for no cold pages, insufficient RAM for a full hit, unavailable backend or busy cache. The exact variant skips shorter keys. |
| `cc_complete(c, wait)` | Poll with 0 or wait with 1. Returns `-EAGAIN` while pending, a positive token count after promotion, or 0 if idle, stale or rejected. The caller must reap the read. Keep the forked worker for this call. |
| `cc_export`, `cc_import` | Exchange one checked v1 envelope. An attached receiver stages one uncommitted record in RAM, including header and IDs. A subsequent import replaces it. `cc_flush` commits it. Forking from a staged base returns `-EAGAIN` until flush. |
| `cc_open_catalog`, `cc_key_at` | Open an existing store with a shared read lock. Iterate the committed keys without reading the page file. Each key is borrowed. `cc_destroy` releases the reader. |

A cache has one owner and one pending read. The async path reads absent unique pages into temporary memory. A replacement invalidates the pending read. Completion checks every page before promotion. `CC_IO_AUTO` tries `io_uring` first and can fall back to a local worker. Check `ring_error`, `ring_reads` and `worker_reads`. `cc_prefetch` issues a kernel readahead hint only. These calls use file descriptors. A hit can come from the filesystem cache.

## Incremental capture

Use `cc_capture_regions` when the engine knows which bytes of a saved
checkpoint remain valid. Save the first checkpoint with `cc_put` or
`cc_capture`. For example, a parent contains 8192 bytes of keys, 8192
bytes of values and 4 bytes of recurrent state. The child adds a row to
each KV array and replaces the state.

```c
const cc_region regions[] = {
    {CC_REGION_APPEND,      0, 8192, new_k, 4096},
    {CC_REGION_APPEND,   8192, 8192, new_v, 4096},
    {CC_REGION_REPLACE, 16384,    4, new_ssm, 4},
};
int64_t rc = cc_capture_regions(cache, parent, child, regions, 3);
```

Use offsets in the **parent** payload, excluding the record header and
token IDs. The regions must partition it in order with no gaps or overlaps.
Each covers at least one byte. Append adds data at that region's end.
Use `NULL, 0` to keep it unchanged. Replace discards the old region and
requires a nonempty new value. The store concatenates the results in order.
The child key must start with all parent IDs and add at least one ID.
The complete child record must fit `record_limit`.

The engine owns the layout. It must verify that the exact parent still
represents the intended state, update any embedded lengths or checksums,
and supply immutable host buffers until return. Use a full capture if those
conditions do not hold. The store cannot infer tensor boundaries or tell
whether an engine rewrote earlier KV rows. No region descriptors persist.

Whole parent pages that still form whole child pages share references,
even at different page indices. The store checks cold shared pages on
read. A shift by part of a page can require rebuilding all following
pages. Align growth to the page size where possible. The child owns its
references and survives parent eviction. Read it with `cc_borrow_exact`
or export a normal `CTXASM01` record. The optional symbol keeps paged ABI 1
and the `CTXPG001` catalog layout.

A negative return publishes nothing. A missing parent returns `-ENOENT`.
A pending import for either key returns `-EAGAIN`. Use `cc_flush` to commit
the import before retrying. On zero, check `cc_status` for a directory
sync error as for [group writes](#group-writes). Success counts as one
capture and one fork. Run `make test-paged` for the [C test](../tests/test_regions.c)
of KV and recurrent state restoration, restart, and recovery.

Python computes parent offsets from the supplied lengths. Use immutable
`bytes` for new data. Example for a parent containing KV then recurrent state:

```python
from context_asm import Append, Replace

db.capture_regions([11, 22], [11, 22, 33], [
    Append(kv_bytes, new_rows),
    Replace(state_bytes, next_state),
])
```

`Append(n)` keeps an unchanged region of `n` bytes. The binding checks
publication status and raises `OSError` on native errors, including a sync
failure. An older library without the symbol raises `NotImplementedError`;
the engine can use a full save instead.

## Group writes

`cc_put_many` and `cc_key_size` are additional symbols in the paged library.
Existing ABI 1 callers still use the same structs and entry points. With an
older shared object, Python's `key_sizes` enumerates the catalog instead;
`put_many` raises `NotImplementedError`.

```python
with Cache(domain, directory, config) as db:
    db.put_many([([1], b"one"), ([2, 3], b"two")])
    assert list(db.key_sizes([[1], [2], [2, 3]])) == [3, 0, 3]
    assert db.match([2, 3], exact=True).payload == b"two"
```

Each record must fit `record_limit`, including the 80-byte header and four
bytes per token ID. The sum of record sizes and the sum of page-rounded
payloads must each fit 128 MiB. All incoming keys must fit together within
the slot and live page budgets. The store evicts older keys as needed,
retains shared pages and counts one capture per incoming key.

A negative return leaves the committed set intact. Split an oversized
group on `-ENOSPC`; duplicate keys are invalid. On zero, check `cc_status`:
a directory sync error after rename leaves the whole generation visible
with uncertain durability. Close and reopen before writing again. Python
raises `OSError` for either kind of I/O error. Successful groups before
a later failure remain committed.

## Place pages across tiers

The arena uses file offsets as addresses, so its virtual size can be much
larger than retained RAM. When effective disk capacity exceeds RAM, only
this mapping uses Linux `MAP_NORESERVE`. This avoids reserving swap for
cold extents under heuristic overcommit. Strict overcommit can still refuse
the allocation. Allow address space for the full mapping and physical memory
for touched pages, metadata, staging, and the engine. The RAM limit is a
retention limit, not a process memory cap or an allocation guarantee.

The file owns committed pages. RAM caches a subset. An optional device mirrors hot pages. A write creates a checkpoint. It does not track later changes in an engine's live tensors. Call `cc_capture` or `cc_fork` again to publish new state.

Register `cc_device` with `cc_set_device`. The engine owns a contiguous buffer, a byte capacity and two callbacks. Return zero from a callback only after the copy finishes. Do not call the cache from a callback. Detach with `cc_set_device(c, NULL)` before freeing the buffer. See the [Apple Metal test](../tests/metal/README.md) for a real device example and [the C test](../tests/test_paged_device.c) for failure handling.

- A lookup tries the device, RAM, then the file for each distinct page. A checksum failure invalidates that device copy. A file error rejects the checkpoint. A lookup that used multiple tiers reports `CC_MIXED`.
- After `promote_after` requests touch a page, the store can upload it to the mirror. LRU replacement frees device slots. Promotion covers at most the first device capacity of distinct pages per lookup. The store also trims retained RAM pages to its budget.
- Page references are local to one store. A hash finds candidates. Length and byte equality decide sharing. `references - unique_pages` counts duplicate references, including repeated pages within a single checkpoint.

### Capacity

Page sizes are powers of two from 4 KiB through 1 MiB. The final short page occupies a full slot. The effective RAM and storage limits round down to whole pages and cannot exceed `slots × ceil(record_limit / page_bytes)` pages. A write that exceeds one store's capacity fails. Otherwise, the least recently used checkpoints leave the index until both slot and page budgets fit. The device mirror does not add capacity for committed keys.

`cc_metrics_read` reports logical payload bytes, physical page counts and retained capacity. Those numbers exclude the model, keys, index, assembly scratch, transient writes, pending read buffer and kernel page cache. Zero retained RAM still needs memory to assemble a contiguous checkpoint. The file budget counts **live unique pages**. Leave room for the catalogs, one page-rounded maximum record, and up to the smaller of 128 MiB and the effective storage limit for group replacement. The sparse file can keep its high water mark when the filesystem does not release holes.

## Inspect and migrate

Close the writer first. Use `ctx top` with a live writer instead. The examples below use the two checkpoints created by the Python example. Choose new destination names each time.

```sh
tools/ctx inspect build/branch-test --json
tools/ctx verify build/branch-test
tools/ctx estimate build/branch-test --page-bytes 4096 16384 65536
tools/ctx migrate build/branch-test build/portable --to v1
tools/ctx migrate build/portable build/repacked --to paged --page-bytes 16384
tools/ctx verify build/repacked
```

`inspect` reads a paged catalog without loading payloads. For a v1 file or folder it reads the full records. Add `--ids` only when you need prompt token IDs. `verify` reads every page and computes SHA-256 for each complete exported record. Neither operation validates engine tensor semantics.

A paged `inspect` or `verify` report distinguishes three quantities:

- `storage_bytes` is the current live page count times page size. Compare it to `storage_limit`.
- `page_file_bytes` and `index_bytes` are the file lengths. A short last page can make `ctx.pages` shorter than the live budgeted bytes. Retired extents can make it longer.
- `allocated_bytes` counts the 512-byte blocks reported by the filesystem for both files. It excludes temporary files and filesystem metadata. Sparse regions can affect this value.

To repack an old store with gaps, migrate it to a fresh paged directory and compare the two verified reports. Avoid truncating `ctx.pages`: active pages can follow a gap.

`estimate` verifies the source and compares fresh layouts without writing them. It holds SHA-256 fingerprints for the distinct pages at each candidate size. `--json` separates repetition within a record from sharing across keys. The smallest store minimizes page slots plus catalog bytes. The estimate excludes filesystem overhead, temporary space and retired extents. It does not predict latency.

`migrate` writes a temporary sibling, closes it, reopens it, and compares the set of record hashes. It publishes the new directory with Linux `renameat2(RENAME_NOREPLACE)`. If the destination already exists, a source is corrupt, or a key would be evicted, migration fails. Keep the source until your engine has reopened the new store. Default target settings match [ctx-llama](../llama-cpp/README.md#keep-a-and-b-in-memory). Set `--slots`, `--record-limit`, `--page-bytes` and `--storage-bytes` to match a different engine.

## Storage format and recovery

The portable wire and export version remains [CTXASM01](cache.md). The local index is `CTXPG001`. All integers below use little endian. Use the reader API for ordinary access.

| File | Layout |
|---|---|
| `ctx.index` | 104-byte header: 8-byte magic, then 64-bit size, key count and page size, 32-byte domain, 64-bit digest, slot count, record limit, storage budget and generation. |
| Each index entry | Three 64-bit fields: token count, payload bytes and recency. Then 32-bit token IDs padded to 8 bytes. One pair of 64-bit values per page: extent number and content hash. |
| `ctx.pages` | Page at `extent × page_bytes`. Only the logical bytes of a short tail participate in hashing. |
| `ctx.stats.json` | Optional last completed request. Independent of recovery. Stores counters and timings without prompts, generated text, IDs or payloads. |

The catalog has a 256 MiB limit. Its digest uses the v1 checksum with the digest field skipped. The page hash is [defined in NASM](../paged/pages.asm). Both detect corruption. Neither authenticates the source.

Upgrade readers before enabling grouped writes. The layout and portable
records are unchanged, and a new reader accepts old catalogs. A full store
may use larger extent numbers while replacing several keys together.
Old readers can reject these generations with `EBADMSG`. To downgrade,
stop writers, use the **new** `tools/ctx migrate` to create a fresh paged
directory with the same four settings, then verify it with the old reader.
Switching back to individual writes alone does not repack existing extents.

The writer syncs new extents before it syncs and renames the next catalog. It syncs the directory before reusing retired extents. Failure after rename leaves durability uncertain. Check `cc_status`, close the handle and reopen before another write. A directory lock keeps other page writers out. The store does not support a shared filesystem that ignores the required locks or sync operations.

Use `make test-paged` for the [fault tests](../tests/test_paged_crash.c). The tests interrupt individual and grouped writes during data transfer, sync and catalog replacement, then reopen and write another checkpoint. They exercise process death and I/O failure, not physical power loss.
