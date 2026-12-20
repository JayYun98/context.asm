"""Synchronous vLLM 0.11.0 V1 connector for dense Llama and Qwen2 KV."""
from dataclasses import dataclass, field
from hashlib import sha256
import json
import logging
from math import prod
import struct

import torch
from vllm import __version__ as vllm_version
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata,
)

from ._store import Store, from_bytes, tensor_bytes

log = logging.getLogger(__name__)


@dataclass
class _Prompt:
    keys: list[bytes]
    local: int
    hits: list[bytes] = field(default_factory=list)
    blocks: list[int] = field(default_factory=list)


@dataclass
class _Step(KVConnectorMetadata):
    domain: bytes
    loads: dict[int, bytes] = field(default_factory=dict)
    saves: dict[int, bytes] = field(default_factory=dict)


def _keys(tokens, salt, size):
    parent = sha256(json.dumps(salt).encode()).digest()
    for end in range(size, len(tokens) + 1, size):
        block = struct.pack(f"<{size}I", *tokens[end-size:end])
        parent = sha256(parent + block).digest()
        yield parent


class ContextAsmConnector(KVConnectorBase_V1):
    def __init__(self, vllm_config, role):
        if vllm_version.split("+")[0] != "0.11.0":
            raise ValueError("ContextAsmConnector requires vLLM 0.11.0")
        super().__init__(vllm_config, role)
        model = vllm_config.model_config
        parallel = vllm_config.parallel_config
        cache = vllm_config.cache_config
        transfer = vllm_config.kv_transfer_config
        if (parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
                or parallel.data_parallel_size != 1 or not model.enforce_eager
                or model.hf_config.model_type not in {"llama", "qwen2"}
                or model.get_sliding_window() is not None
                or model.dtype not in (torch.float16, torch.bfloat16)
                or cache.cache_dtype != "auto" or vllm_config.speculative_config
                or transfer.kv_role != "kv_both"):
            raise ValueError("requires eager single-GPU dense Llama/Qwen2, auto KV, kv_both")
        self.size = cache.block_size
        self.dtype = model.dtype
        self.layers = tuple(f"model.layers.{i}.self_attn.attn"
                            for i in range(model.get_num_layers(parallel)))
        self.shape = (len(self.layers), 2, self.size, model.get_num_kv_heads(parallel),
                      model.get_head_size())
        identity = ["vllm-0.11.0", model.compute_hash(), str(self.dtype), self.shape]
        self.store = Store(transfer.kv_connector_extra_config, model.model, identity,
                           prod(self.shape) * self.dtype.itemsize)
        self.pending = {}
        self.active = {}
        self.tensors = {}
        self.saved = set()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        rid = request.request_id
        self.pending.pop(rid, None)
        tokens = request.prompt_token_ids
        if (not tokens or request.prompt_embeds is not None or request.mm_features
                or request.lora_request is not None or request.sampling_params is None
                or request.sampling_params.prompt_logprobs is not None
                or num_computed_tokens % self.size):
            return 0, False
        local = num_computed_tokens // self.size
        prompt = _Prompt(list(_keys(tokens, request.cache_salt, self.size)), local)
        self.pending[rid] = prompt
        limit = (len(tokens) - 1) // self.size
        if local < limit:
            try:
                with self.store.open() as db:
                    for key in prompt.keys[local:limit]:
                        data = self.store.read(db, key)
                        if data is None:
                            break
                        prompt.hits.append(data)
            except OSError as exc:
                log.warning("KV lookup failed: %s", exc)
                prompt.hits.clear()
        return len(prompt.hits) * self.size, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        rid = request.request_id
        self.active.pop(rid, None)
        prompt = self.pending.pop(rid, None)
        if num_external_tokens != (len(prompt.hits) * self.size if prompt else 0):
            raise RuntimeError("external KV allocation does not match lookup")
        if prompt:
            (ids,) = blocks.get_block_ids()
            prompt.blocks = list(ids)
            self.active[rid] = prompt

    def build_connector_meta(self, scheduler_output):
        self.pending.clear()
        step = _Step(self.store.domain)
        cached = scheduler_output.scheduled_cached_reqs
        starts = {req.req_id: req.num_computed_tokens
                  for req in scheduler_output.scheduled_new_reqs}
        for i, rid in enumerate(cached.req_ids):
            starts[rid] = cached.num_computed_tokens[i]
            extra = cached.new_block_ids[i]
            if rid in self.active and extra and not cached.resumed_from_preemption[i]:
                (ids,) = extra
                self.active[rid].blocks.extend(ids)
        for rid, start in starts.items():
            prompt = self.active.get(rid)
            if not prompt:
                continue
            if prompt.hits and start != (prompt.local + len(prompt.hits)) * self.size:
                raise RuntimeError("unexpected KV load offset")
            for pos, data in enumerate(prompt.hits, prompt.local):
                step.loads[prompt.blocks[pos]] = data
            prompt.hits.clear()
            end = (start + scheduler_output.num_scheduled_tokens[rid]) // self.size
            for pos in range(start // self.size, min(end, len(prompt.keys))):
                step.saves[prompt.blocks[pos]] = prompt.keys[pos]
            if end >= len(prompt.keys):
                del self.active[rid]
        return step

    def request_finished(self, request, block_ids):
        self.pending.pop(request.request_id, None)
        self.active.pop(request.request_id, None)
        return False, None

    def register_kv_caches(self, kv_caches):
        self.tensors.clear()
        if set(self.layers) != kv_caches.keys():
            raise ValueError("unexpected attention layers")
        count = kv_caches[self.layers[0]].shape[1]
        expected = (2, count, *self.shape[2:])
        if any(t.shape != expected or t.dtype != self.dtype for t in kv_caches.values()):
            raise ValueError("expected FlashAttention KV layout and model dtype")
        self.tensors = dict(kv_caches)

    def start_load_kv(self, forward_context, **kwargs):
        self.saved.clear()
        step = self._get_connector_metadata()
        if step.domain != self.store.domain or not self.tensors:
            raise RuntimeError("worker cache does not match scheduler")
        count = self.tensors[self.layers[0]].shape[1]
        if any(not 0 <= block < count for block in step.loads.keys() | step.saves.keys()):
            raise RuntimeError("invalid physical block")
        for block, data in step.loads.items():
            page = from_bytes(data, self.dtype).reshape(self.shape)
            for layer, src in zip(self.layers, page):
                self.tensors[layer][:, block].copy_(src)

    def wait_for_layer_load(self, layer_name):
        pass

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        if self.tensors.get(layer_name) is not kv_layer:
            raise RuntimeError("unregistered KV layer")
        self.saved.add(layer_name)

    def wait_for_save(self):
        step = self._get_connector_metadata()
        if not step.saves or self.saved != self.tensors.keys():
            return
        self.saved.clear()
        try:
            with self.store.open() as db:
                for block, key in step.saves.items():
                    page = torch.stack([self.tensors[name][:, block] for name in self.layers])
                    self.store.put(db, key, tensor_bytes(page))
        except OSError as exc:
            log.warning("KV save failed: %s", exc)

    def shutdown(self):
        self.clear_connector_metadata()
        self.pending.clear()
        self.active.clear()
        self.tensors.clear()
        self.saved.clear()
