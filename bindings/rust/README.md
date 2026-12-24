# Rust bindings for context.asm

On Linux x86-64, run `make paged` at the repository root. Use Rust 1.70 or
later and add `context-asm = { path = "bindings/rust" }` to your dependencies.
Adjust the path relative to your manifest. For an installed build, set
`CONTEXT_ASM_LIBDIR` to the directory containing the matching
`libcontext-paged.a`. Run `make test-rust` to exercise the native store.

## Save a group and extend a checkpoint

Pass an existing, dedicated directory to `Cache::open`. Use a domain that
identifies the model, tokenizer, engine, state layout, and trust boundary.
This example saves two keys together, then extends the first key. Its payload
contains two KV bytes, three bytes of mutable state, and a trailing marker.

```rust
use context_asm::Region::{Append, Keep, Replace};
use context_asm::{Cache, Config, TierCosts};
use std::io::Result;
use std::path::Path;

pub fn example(dir: &Path, domain: [u8; 32]) -> Result<Option<usize>> {
    let mut cache = Cache::open(dir, domain, Config::default())?;
    let prompt = [11, 22, 33, 44];
    let parent = &prompt[..2];
    cache.put_many(&[(parent, b"kvold!"), (&[7], b"other")])?;
    cache.capture_regions(
        parent,
        &prompt[..3],
        &[Append(2, b"+"), Replace(3, b"new"), Keep(1)],
    )?;

    cache.set_costs(Some(TierCosts { ram: 1, device: 0, file: 5, token: 10 }))?;
    let plan = cache.plan_prefix(&prompt, prompt.len() - 1, 1)?;
    if plan.tokens != 0 {
        if let Some(hit) = cache.lookup_exact(&prompt[..plan.tokens])? {
            assert_eq!(hit.tokens, 3);
            assert_eq!(hit.payload, b"kv+new!");
            return Ok(Some(hit.tokens));
        }
    }
    Ok(None)
}
```

`put_many` requires a writable file store. Supply 1 to 128 distinct keys
with nonempty payloads. Each record must fit `record_limit`. Both the record
total and the page-rounded payload total must fit 128 MiB. A rejected
[group](../../docs/paged.md#group-writes) publishes nothing.

`capture_regions` also works with a RAM-only `Cache::new`. The child must
strictly extend the exact parent key. Cover every parent byte in order.
Each length consumes at least one **parent** byte. `Append` adds bytes after
that region, `Keep(n)` means `Append(n, &[])`, and `Replace` requires a
nonempty replacement. Flush a pending import for either key before retrying.
Both methods borrow their inputs only until they return.

Both methods check the native result and `cc_status`. A directory sync error
after publication returns an error even though the new generation is visible.
Close and reopen the store to check its contents before writing again.

## Choose a prefix without reading payloads

Set per-page costs and a positive per-token cost in the same units.
`set_costs(None)` resets the handle and disables planning. A read-only
`Cache::inspect` handle can price and look up keys but cannot publish them.

Pass the whole prompt, an inclusive token limit up to its length, and a
positive alignment. A limit of zero excludes all saved keys. The
[planner](../../docs/tiering.md#choose-a-complete-prefix) includes remaining
prefill in `total`. Cold prefill wins ties, then the longer saved prefix.
Use `tokens` for the decision because reported costs can saturate.

Use `plan.should_save(hits, restore, write, retain)` to price a new checkpoint
for that same input. Supply its total restore cost per hit and one-time write
and retention costs. The calculation uses the best existing path, not the
cold cost. Ties skip the write. If `total` saturated, this is a lower bound
on the savings.

If `tokens` is zero or the exact lookup misses, prefill from scratch.
The example returns `None` in either case.
Validate the returned state before resuming the engine. Consume the borrowed
`Hit` before calling another method that takes `&mut Cache`.
