"""Linux x86-64. Real PyTorch and context.asm, CPU engine fixtures."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from context_asm import Cache


class ConnectorBase:
    def __init__(self, vllm_config, role):
        self._role = role
        self._connector_metadata = None

    def bind_connector_metadata(self, connector_metadata):
        self._connector_metadata = connector_metadata

    def clear_connector_metadata(self):
        self._connector_metadata = None

    def _get_connector_metadata(self):
        assert self._connector_metadata is not None
        return self._connector_metadata


class StorageBase:
    def register_mem_pool_host(self, mem_pool_host):
        self.mem_pool_host = mem_pool_host


with patch.dict(sys.modules, {
    "vllm": NS(__version__="0.11.0"),
    "sglang": NS(__version__="0.5.6"),
    "vllm.distributed.kv_transfer.kv_connector.v1.base":
        NS(KVConnectorBase_V1=ConnectorBase, KVConnectorMetadata=object),
    "sglang.srt.mem_cache.hicache_storage": NS(HiCacheStorage=StorageBase),
}):
    from context_asm_connectors.vllm import ContextAsmConnector
    from context_asm_connectors.sglang import ContextAsmStorage


class Case(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir="build")
        self.addCleanup(tmp.cleanup)
        self.options = dict(path=str(Path(tmp.name).resolve()), domain="tenant",
                            model_digest="a" * 64, slots=4, storage_bytes=4 << 20)


class VllmTest(Case):
    def connector(self, role="scheduler", model="demo", **options):
        cfg = NS(model_config=NS(model=model, enforce_eager=True,
                                 hf_config=NS(model_type="llama"), dtype=torch.bfloat16,
                                 get_sliding_window=lambda: None, get_num_layers=lambda p: 2,
                                 get_num_kv_heads=lambda p: 1, get_head_size=lambda: 32,
                                 compute_hash=lambda: model),
                 cache_config=NS(block_size=16, cache_dtype="auto"),
                 parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                                    data_parallel_size=1),
                 speculative_config=None,
                 kv_transfer_config=NS(kv_role="kv_both",
                                       kv_connector_extra_config=self.options | options))
        return ContextAsmConnector(cfg, role)

    def setUp(self):
        super().setUp()
        self.sched = self.connector()
        self.worker = self.connector("worker")
        self.kv = {f"model.layers.{i}.self_attn.attn":
                   torch.arange(2 * 6 * 16 * 32).reshape(2, 6, 16, 1, 32).bfloat16() + i * 8192
                   for i in (0, 1)}
        self.worker.register_kv_caches(self.kv)
        self.req = NS(request_id="r", prompt_token_ids=list(range(33)), cache_salt="salt",
                      lora_request=None, prompt_embeds=None, mm_features=[],
                      sampling_params=NS(prompt_logprobs=None))

    def step(self, start, count, blocks, *, new=True, local=0, resume=False):
        if new or resume:
            self.sched.update_state_after_alloc(self.req, NS(get_block_ids=lambda: (blocks,)),
                                                start - local)
        reqs = [NS(req_id="r", num_computed_tokens=start)] if new else []
        cached = NS(req_ids=[] if new else ["r"], num_computed_tokens=[start],
                    resumed_from_preemption=[resume], new_block_ids=[(blocks,)])
        return self.sched.build_connector_meta(NS(scheduled_new_reqs=reqs,
                                                  scheduled_cached_reqs=cached,
                                                  num_scheduled_tokens={"r": count}))

    def forward(self, meta, layers=2):
        self.worker.bind_connector_metadata(meta)
        self.worker.start_load_kv(NS())
        for name, tensor in list(self.kv.items())[:layers]:
            self.worker.wait_for_layer_load(name)
            self.worker.save_kv_layer(name, tensor, NS())
        self.worker.wait_for_save()
        self.worker.clear_connector_metadata()

    def lookup(self, count, local=0):
        self.assertEqual(self.sched.get_num_new_matched_tokens(self.req, local), (count, False))

    def test_cold_and_restored_greedy_attention(self):
        rng = torch.Generator().manual_seed(19)
        embeddings = torch.randn(64, 32, generator=rng)
        weights = torch.randn(2, 3, 32, 32, generator=rng) / 6

        def run(start, blocks):
            for cache in self.kv.values():
                cache.zero_()
            self.lookup(start)
            meta = self.step(start, 33 - start, blocks)
            self.worker.bind_connector_metadata(meta)
            self.worker.start_load_kv(NS())
            tokens = self.req.prompt_token_ids.copy()
            for pos in range(start, 40):
                x = embeddings[tokens[pos]]
                for (name, cache), w in zip(self.kv.items(), weights):
                    self.worker.wait_for_layer_load(name)
                    q, k, v = w @ x
                    cache[:, blocks[pos // 16], pos % 16, 0] = torch.stack([k, v])
                    keys, values = cache[:, blocks].flatten(1, 3)[:, :pos + 1].float()
                    x = (keys @ q / 6).softmax(0) @ values
                    if pos == 32:
                        self.worker.save_kv_layer(name, cache, NS())
                if pos == 32:
                    self.worker.wait_for_save()
                    self.worker.clear_connector_metadata()
                if pos >= 32:
                    tokens.append(int((embeddings @ x).argmax()))
            self.sched.request_finished(self.req, blocks)
            return tokens[33:]

        cold = run(0, [4, 1, 3])
        self.assertEqual(run(32, [2, 5, 1]), cold)

    def test_chunks_restart_local_hit_and_preemption(self):
        self.lookup(0)
        self.forward(self.step(0, 9, [4]))
        self.lookup(0)
        self.forward(self.step(9, 24, [1, 3], new=False))
        self.assertEqual(self.sched.request_finished(self.req, [4, 1, 3]), (False, None))
        self.sched.shutdown()
        self.sched = self.connector()
        self.lookup(32)
        self.lookup(16, local=16)
        meta = self.step(32, 1, [1, 5, 3], new=False, local=16, resume=True)
        expected = [t[:, 1].clone() for t in self.kv.values()]
        for t in self.kv.values():
            t.zero_()
        self.forward(meta)
        for t, page in zip(self.kv.values(), expected):
            self.assertTrue(torch.equal(t[:, 5], page))
            self.assertEqual(t[:, :5].count_nonzero(), 0)
        self.worker.shutdown()

    def test_prefix_identity_and_last_logit(self):
        self.lookup(0)
        self.forward(self.step(0, 33, [4, 1, 3]))
        for option in (dict(model="other"), dict(domain="other"), dict(model_digest="b" * 64)):
            other = self.connector(**option)
            self.assertEqual(other.get_num_new_matched_tokens(self.req, 0), (0, False))
        self.req.cache_salt = "other"
        self.lookup(0)
        self.req.cache_salt = "salt"
        self.req.prompt_token_ids[0] += 1
        self.lookup(0, local=16)
        self.req.prompt_token_ids = list(range(32))
        self.lookup(16)
        self.req.mm_features = [object()]
        self.lookup(0)

    def test_snapshot_survives_eviction_and_lock_misses(self):
        self.sched = self.connector(slots=2)
        self.worker = self.connector("worker", slots=2)
        self.worker.register_kv_caches(self.kv)
        self.lookup(0)
        self.forward(self.step(0, 33, [4, 1, 3]))
        path, = Path(self.options["path"]).iterdir()
        with Cache.inspect(path):
            self.lookup(0)
        self.lookup(32)
        meta = self.step(32, 1, [2, 5, 3])
        expected = [t[:, [4, 1]].clone() for t in self.kv.values()]
        self.req.prompt_token_ids[0] += 1
        self.lookup(0)
        self.forward(self.step(0, 33, [2, 3, 4]))
        self.req.prompt_token_ids[0] -= 1
        self.lookup(0)
        for t in self.kv.values():
            t.zero_()
        self.forward(meta)
        for t, page in zip(self.kv.values(), expected):
            self.assertTrue(torch.equal(t[:, [2, 5]], page))

    def test_partial_layer_and_invalid_worker(self):
        self.lookup(0)
        self.forward(self.step(0, 33, [4, 1, 3]), layers=1)
        self.lookup(0)
        with self.assertRaises(ValueError):
            self.worker.register_kv_caches({name: t.transpose(2, 3) for name, t in self.kv.items()})
        with self.assertRaises(RuntimeError):
            self.step(16, 17, [4, 1, 3])


class Pool:
    layout = "layer_first"
    head_num = 2
    head_dim = 4
    layer_num = end_layer = 2
    start_layer = 0
    page_size = 4
    size = 16
    dtype = torch.float16

    def __init__(self):
        self.buffer = torch.arange(512, dtype=self.dtype).reshape(2, 2, 16, 2, 4)

    def get_dummy_flat_data_page(self):
        return torch.zeros(128, dtype=self.dtype)

    def get_data_page(self, i):
        return self.buffer[:, :, i:i + 4].flatten()

    def set_from_flat_data_page(self, i, page):
        self.buffer[:, :, i:i + 4].copy_(page.reshape(2, 2, 4, 2, 4))


class HiCacheTest(Case):
    def backend(self, rank=0, model="demo", pool=None, **options):
        cfg = NS(tp_rank=rank, tp_size=2, is_mla_model=False, model_name=model,
                 is_page_first_layout=False, extra_config=self.options | options)
        storage = ContextAsmStorage(cfg, {})
        storage.register_mem_pool_host(pool or self.pool)
        return storage

    def setUp(self):
        super().setUp()
        self.pool = Pool()
        self.db = self.backend()
        self.keys = [sha256(bytes([i])).hexdigest() for i in range(3)]

    def test_bad_config_and_unaligned_pages(self):
        for option in (dict(domain=""), dict(model_digest="placeholder"), dict(path="relative")):
            with self.assertRaises(ValueError):
                self.backend(**option)
        self.assertEqual(self.db.batch_set_v1(self.keys[:1], torch.arange(1, 5)), [False])
        self.assertEqual(self.db.batch_exists(self.keys), 0)

    def test_generic_restart_prefix_hole_and_clear(self):
        a, b, c = self.keys
        pages = [self.pool.get_data_page(i) for i in (0, 4)]
        with ThreadPoolExecutor(2) as executor:
            self.assertTrue(executor.submit(self.db.batch_set, [a, c], pages).result())
            self.assertEqual(executor.submit(self.db.batch_exists, self.keys, NS()).result(), 1)
        db = self.backend()
        targets = [torch.full_like(pages[0], -1) for _ in self.keys]
        results = db.batch_get(self.keys, targets)
        self.assertIs(results[0], targets[0])
        self.assertTrue(torch.equal(results[0], pages[0]))
        self.assertIsNone(results[1])
        self.assertTrue((targets[1] == -1).all())
        self.assertTrue(torch.equal(results[2], pages[1]))
        db.clear()
        self.assertFalse(self.backend().exists(a))
        self.assertTrue(self.db.set(b, pages[1]))
        self.assertTrue(torch.equal(self.db.get(b), pages[1]))

    def test_v1_offsets_and_missing_page(self):
        pages = [self.pool.get_data_page(i) for i in (8, 0)]
        self.assertEqual(self.db.batch_set_v1(self.keys[:2], torch.tensor([8, 9, 10, 11, 0, 1, 2, 3])),
                         [True, True])
        self.pool.buffer.zero_()
        self.assertEqual(self.db.batch_get_v1(self.keys, torch.arange(4, 16), NS()),
                         [True, True, False])
        for i, page in enumerate(pages):
            self.assertTrue(torch.equal(self.pool.get_data_page(4 + 4 * i), page))
        self.assertEqual(self.db.batch_get_v1(self.keys[:1], torch.tensor([12, 13, 15, 14])),
                         [False])
        self.assertEqual(self.pool.get_data_page(12).count_nonzero(), 0)

    def test_rank_shape_dtype_domain_and_damaged_record(self):
        key = self.keys[0]
        page = self.pool.get_data_page(0)
        self.assertFalse(self.db.set(key, page.reshape(2, -1)))
        self.assertFalse(self.db.set("bad", page))
        self.assertTrue(self.db.set(key, page))
        self.assertIsNone(self.db.get(key, page.bfloat16()))
        path, = Path(self.options["path"]).iterdir()
        other = Pool()
        other.head_num, other.head_dim = 4, 2
        for option in (dict(rank=1), dict(pool=other), dict(model="other"),
                       dict(domain="other"), dict(model_digest="b" * 64)):
            self.assertFalse(self.backend(**option).exists(key))
        with Cache.inspect(path) as db:
            ids, size = db.entries()[0]
            config, domain = db.config, db.domain
        with Cache(domain, path, config) as db:
            db.put(ids, bytes(size))
        self.assertFalse(self.db.exists(key))
        self.assertIsNone(self.db.get(key))
