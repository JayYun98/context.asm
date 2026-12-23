# Persist KV pages with context.asm

Use one optional plugin per engine environment on Linux x86-64. Each plugin
stores complete KV pages through [the Python binding](../bindings/python/context_asm/__init__.py).
The engines use different keys and layouts. They cannot exchange pages.
Neither plugin saves sampler state, logits, or a complete generation session.

## Prepare the host

Use Python 3.12 and separate virtual environments. The pinned engines require
different PyTorch releases. Run from the repository root in each environment.
Build with Make, NASM, a C compiler and binutils.

```sh
make paged
export PYTHONPATH="$PWD/connectors:$PWD/bindings/python${PYTHONPATH:+:$PYTHONPATH}"
export CONTEXT_ASM_LIB="$PWD/build/libcontext-paged.so.1"
```

Set these variables for every engine process. Choose an absolute `path` on a
private local filesystem that supports [directory locks](../docs/paged.md).
Use one engine instance per store. Workers and scheduler must see the same
path. The plugin creates a directory per identity under it.

Replace `/srv/models/llama` and the example settings below before launch:

- Set `domain` to a unique deployment and tenant ID. Change it for a different
  execution profile, including RoPE, quantization, or attention settings.
- Set `model_digest` to the lowercase SHA-256 digest of the weights and model
  configuration. Compute it when you prepare the model. The plugins require
  this string and also include the engine model name in the identity.
  They cannot detect a file replaced in place. Restart with a new identity
  after a weight change. Use only trusted storage. The checksum detects damage,
  but anyone with write access can replace data.
- Set `slots` to the number of complete pages to retain, up to 1024.
  The default is 128. `storage_bytes` defaults to 1073741824 per identity.
  Allow room for each page plus a 32-byte tag, rounded up to 64 KiB.
  Use a new directory to change capacity. The native catalog checks both limits.

## vLLM 0.11.0

Install [vLLM 0.11.0](https://pypi.org/project/vllm/0.11.0/) in its own environment.
Use a dense Llama or Qwen2 text model on one GPU with FlashAttention, eager
execution, FP16 or BF16 weights and automatic KV dtype.

```sh
python -m pip install 'vllm==0.11.0'
VLLM_USE_V1=1 VLLM_ATTENTION_BACKEND=FLASH_ATTN \
vllm serve /srv/models/llama --enforce-eager --block-size 16 \
  --kv-transfer-config '{
    "kv_connector": "ContextAsmConnector",
    "kv_connector_module_path": "context_asm_connectors.vllm",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {
      "path": "/srv/private/context-kv",
      "domain": "tenant-a-profile-1",
      "model_digest": "REPLACE_WITH_MODEL_DIGEST"
    }
  }'
```

The [V1 connector](https://docs.vllm.ai/en/v0.11.0/api/vllm/distributed/kv_transfer/kv_connector/v1/base.html)
chains each block's token IDs with the previous digest and request salt.
It skips local hits, stops at the first missing block and leaves at least one
token for logits. Only complete prompt blocks with all layers enter the store.
The worker expects each layer in `[2, blocks, tokens, KV heads, head size]` order.
It copies into the physical blocks assigned for this request.

Transfers are synchronous. The scheduler keeps a copy of each verified hit in
step metadata so eviction cannot invalidate a scheduled load. Budget host
memory for all hits in a batch and copies during transfer. Long prompts can
stall scheduling. For a cold comparison, use a fresh domain and restart the
engine with the same settings for the warm run to discard local GPU hits.

Sliding windows, speculative decoding and distributed execution are unsupported.
Requests with LoRA, multimodal features, prompt embeddings or prompt logprobs
bypass this store. An incompatible worker or allocation stops execution before
attention can consume a promised block.

## SGLang 0.5.6

Install [SGLang 0.5.6](https://pypi.org/project/sglang/0.5.6/) in a second
environment. Size the host pool for [HiCache](https://docs.sglang.io/docs/advanced_features/hicache_best_practices).
Use a fixed text model with FP16 or BF16 KV. Use one tenant and adapter
configuration per server. HiCache passes chained token hashes to storage,
without request details such as adapter identity or multimodal inputs.

```sh
python -m pip install 'sglang==0.5.6'
python -m sglang.launch_server --model-path /srv/models/llama \
  --enable-hierarchical-cache --page-size 16 --hicache-mem-layout layer_first \
  --hicache-write-policy write_through --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config '{
    "backend_name": "context_asm",
    "module_path": "context_asm_connectors.sglang",
    "class_name": "ContextAsmStorage",
    "interface_v1": true,
    "path": "/srv/private/context-kv",
    "domain": "tenant-a-profile-1",
    "model_digest": "REPLACE_WITH_MODEL_DIGEST"
  }'
```

The [dynamic backend](https://github.com/sgl-project/sglang/blob/v0.5.6/python/sglang/srt/mem_cache/storage/backend_factory.py)
uses the host pool's pages. Set `interface_v1` to false to use the flat
tensor API. Each call opens and closes a cache on its own thread. The backend
serializes access across backup and prefetch threads. It isolates TP ranks,
layer ranges, page sizes, layouts, head dimensions and dtypes. MLA requires
one rank. The split K/V layout is unsupported.

For contiguous MHA `page_first` CPU pools, the v1 calls view K and V as
two byte ranges per page. Backup takes one immutable snapshot before
handing it to a hash worker. Restore copies verified bytes to the requested
K and V ranges. Other layouts and strided buffers use the pool's page
methods. Both paths use the same record bytes for a given layout. Changing
the layout selects a different cache domain.

The v1 controller's `batch_exists(keys, extra_info)` checks consecutive
committed keys and lengths. This is a candidate prefix. A checked fetch
is still required: it reads each body, checks the native pages and verifies
the original SHA-256 over the domain, key and KV bytes before copying to
the host pool. Missing or corrupt pages leave their destinations untouched.
The controller counts completion only up to the first failure. A standalone
`exists`, a probe without extra info and flat API probes still read and verify
the data. A busy store or I/O failure can drop a write or cause a miss.

Two optional keys in the SGLang storage configuration control CPU and
write cost. They do not change the cache identity.

- `batch_pages` (1–128, default 16) caps the pages published in one
  [file generation](../docs/paged.md#group-writes). The backend reduces
  the count to fit the slot, storage and 128 MiB group limits. A repeated
  key starts a new group. An error can leave earlier groups committed.
  Set 1 for individual writes. An older ABI 1 library uses individual
  writes automatically. Upgrade all readers **before** enabling groups
  on an existing store; [downgrade may require repacking](../docs/paged.md#storage-format-and-recovery).
- `hash_workers` (1–8) bounds parallel SHA-256 work on pages of at least
  64 KiB. For v1 MHA `page_first` with at least four CPUs in the affinity
  mask, the default is one less than the CPU count, capped at five.
  Other configurations default to the CPU count capped at four. This
  setting does not pin threads or account for CPU quotas. The owning thread
  handles tensors and the native cache. It can publish a group while
  workers hash the next one. If it cannot start a worker, it finishes
  the batch serially. Use 1 on a CPU-constrained server. Both
  settings affect temporary memory; each pending record holds a page.

`clear()` replaces records in this identity with invalid markers. It does
not erase files or clear the engine's GPU and host caches.

## Run the CPU checks

With the host variables above, use either engine environment or install
NumPy and CPU PyTorch alone. The fixtures supply the engine callbacks.
The tests exercise real tensors and the native file store under `build/`.
A two-layer CPU attention fixture compares all eight greedy IDs after restoring
32 prompt positions. This checks KV reuse without running a model server.

```sh
python -B -m unittest discover -s tests/connectors -v
```

To disable the plugins, remove the KV transfer config or the HiCache storage
backend and extra config flags. Existing records remain on disk.
