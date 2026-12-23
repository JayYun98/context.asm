"""Linux x86-64. Real PyTorch and context.asm, CPU engine fixtures."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import struct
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
        return torch.zeros(2 * self.layer_num * self.page_size * self.head_num * self.head_dim,
                           dtype=self.dtype)

    def get_data_page(self, i):
        return self.buffer[:, :, i:i + 4].flatten()

    def set_from_flat_data_page(self, i, page):
        target = self.buffer[:, :, i:i + 4]
        target.copy_(page.reshape_as(target))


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
        for option in (dict(domain=""), dict(model_digest="placeholder"), dict(path="relative"),
                       dict(hash_workers=0), dict(hash_workers=True), dict(hash_workers=9),
                       dict(batch_pages=0), dict(batch_pages=129), dict(batch_pages=False)):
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

    def test_v1_advisory_probe_and_checked_fetch(self):
        db = self.backend(interface_v1=True)
        a, b, c = self.keys
        indices = torch.arange(8)
        self.assertEqual(db.batch_set_v1([a, b], indices), [True, True])
        first = self.pool.get_data_page(0)
        # Same size, valid native checksums, wrong connector tag.
        with db.store.open() as writer:
            ident = struct.unpack("<8I", bytes.fromhex(b))
            writer.put(ident, bytes(32 + first.nbytes))
        self.assertEqual(db.batch_exists([a, b, c], NS()), 2)
        self.assertEqual(db.batch_exists([a, "bad", b], NS()), 1)
        self.assertEqual(db.batch_exists([a, b, c]), 1)
        self.assertFalse(db.exists(b))
        self.pool.buffer.fill_(-1)
        self.assertEqual(db.batch_get_v1([a, b], indices, NS()), [True, False])
        self.assertTrue(torch.equal(self.pool.get_data_page(0), first))
        self.assertTrue((self.pool.get_data_page(4) == -1).all())
        db.clear()
        self.assertEqual(db.batch_exists([a, b], NS()), 0)

    def test_v1_hash_thread_exhaustion(self):
        pool = Pool()
        pool.head_dim = 1024
        pool.buffer = torch.randn(2, 2, 16, 2, pool.head_dim,
                                  generator=torch.Generator().manual_seed(13)).half()
        db = self.backend(pool=pool, interface_v1=True, hash_workers=2)
        expected = pool.buffer.clone()
        indices, keys = torch.arange(16), self.keys + ["a" * 64]
        with patch("threading.Thread.start", side_effect=RuntimeError("can't start new thread")):
            self.assertEqual(db.batch_set_v1(keys, indices), [True] * 4)
            pool.buffer.zero_()
            self.assertEqual(db.batch_get_v1(keys, indices), [True] * 4)
        self.assertTrue(torch.equal(expected, pool.buffer))

        submit = ThreadPoolExecutor.submit
        calls = 0

        def fail_second(executor, fn, *args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("can't start new thread")
            return submit(executor, fn, *args)

        pool.buffer.zero_()
        with patch.object(ThreadPoolExecutor, "submit", fail_second):
            self.assertEqual(db.batch_get_v1(keys, indices), [True] * 4)
        self.assertEqual(calls, 2)
        self.assertTrue(torch.equal(expected, pool.buffer))

    def test_large_page_order_and_tag_compatibility(self):
        pool = Pool()
        pool.head_dim = 1024
        pool.buffer = torch.randn(2, 2, 16, 2, pool.head_dim,
                                  generator=torch.Generator().manual_seed(42)).half()
        db = self.backend(pool=pool, interface_v1=True, hash_workers=2)
        keys = self.keys + ["a" * 64]
        expected = pool.buffer.clone()
        order = torch.arange(16).reshape(4, 4).flip(0).flatten()
        self.assertEqual(db.batch_set_v1(keys, order), [True] * 4)
        # Independent v1 reader: verify the original byte serialization.
        with Cache.inspect(db.store.path) as reader:
            for i, key in enumerate(keys):
                digest = bytes.fromhex(key)
                raw = pool.get_data_page(12 - i * 4).numpy().tobytes()
                tag = sha256(reader.domain + digest + raw).digest()
                ids = struct.unpack("<8I", digest)
                self.assertEqual(reader.match(ids, exact=True).payload, tag + raw)
        pool.buffer.zero_()
        keys[1] = "invalid"
        self.assertEqual(db.batch_get_v1(keys, order), [True, False, True, True])
        expected[:, :, 8:12].zero_()
        self.assertTrue(torch.equal(pool.buffer, expected))

    def test_v1_attention_continuation_after_restart(self):
        rng = torch.Generator().manual_seed(23)
        embeddings = torch.randn(64, 8, generator=rng)
        layers = torch.randn(2, 3, 8, 8, generator=rng) / 3
        prompt = [9, 19, 6, 8, 4, 3, 21, 20, 12]

        def run(pool, start):
            tokens = prompt.copy()
            scores = []
            for pos in range(start, 16):
                x = embeddings[tokens[pos]]
                for layer, w in enumerate(layers):
                    q, k, v = (w @ x).reshape(3, 2, 4)
                    pool.buffer[:, layer, pos] = torch.stack([k, v])
                    keys, values = pool.buffer[:, layer, :pos + 1].float()
                    weights = ((keys * q).sum(-1) / 2).softmax(0)
                    x = (weights.unsqueeze(-1) * values).sum(0).flatten()
                if pos >= 8:
                    scores.append(embeddings @ x)
                    tokens.append(int(scores[-1].argmax()))
            return tokens[len(prompt):], torch.stack(scores)

        expected, logits = run(self.pool, 0)
        keys, indices = self.keys[:2], torch.arange(8)
        writer = self.backend(interface_v1=True)
        self.assertEqual(writer.batch_set_v1(keys, indices), [True, True])
        fresh = Pool()
        fresh.buffer.zero_()
        self.assertFalse(torch.equal(run(fresh, 8)[1], logits))
        reader = self.backend(interface_v1=True, pool=fresh)
        self.assertEqual(reader.batch_exists(keys, NS()), 2)
        self.assertEqual(reader.batch_get_v1(keys, indices), [True, True])
        got, restored = run(fresh, 8)
        self.assertEqual(got, expected)
        self.assertTrue(torch.equal(restored, logits))

    def test_v1_clear_between_probe_and_fetch(self):
        db = self.backend(interface_v1=True)
        indices = torch.arange(12)
        self.assertTrue(all(db.batch_set_v1(self.keys, indices)))
        self.assertEqual(db.batch_exists(self.keys, NS()), 3)
        self.backend().clear()
        self.pool.buffer.fill_(-1)
        self.assertEqual(db.batch_get_v1(self.keys, indices, NS()), [False] * 3)
        self.assertTrue((self.pool.buffer == -1).all())

    def test_page_first_planes_reorder_overwrite_and_reject(self):
        pool = Pool()
        pool.layout = "page_first"
        pool.dtype = torch.bfloat16
        pool.kv_buffer = torch.arange(512).reshape(2, 16, 2, 2, 4).to(pool.dtype)
        pool.get_data_page = lambda i: self.fail("unexpected flat snapshot")
        pool.set_from_flat_data_page = lambda i, data: self.fail("unexpected flat restore")
        db = self.backend(pool=pool, interface_v1=True)
        a, b, _ = self.keys
        indices = torch.arange(16).reshape(4, 4)
        order = indices[[3, 1, 0]].flatten()
        self.assertEqual(db.batch_set_v1(self.keys, order), [True] * 3)
        self.assertTrue(torch.equal(db.get(a), pool.kv_buffer[:, 12:16].flatten()))
        pool.kv_buffer[:, 12:16].neg_()
        self.assertEqual(db.batch_set_v1([a], indices[3]), [True])
        saved = pool.kv_buffer
        pool.kv_buffer = torch.full_like(saved, -1)
        with db.store.open() as cache:
            cache.put(struct.unpack("<8I", bytes.fromhex(b)), bytes(db.store.size + 32))
        dest = indices[[2, 0, 3]].flatten()
        self.assertEqual(db.batch_get_v1(self.keys, dest), [True, False, True])
        self.assertTrue(torch.equal(pool.kv_buffer[:, 8:12], saved[:, 12:16]))
        self.assertTrue(torch.equal(pool.kv_buffer[:, 12:16], saved[:, :4]))
        self.assertTrue((pool.kv_buffer[:, :8] == -1).all())
        self.assertEqual(db.batch_set_v1([b], indices[2]), [True])
        self.assertTrue(torch.equal(db.get(b), saved[:, 12:16].flatten()))

    def test_page_first_strided_pool_uses_page_accessors(self):
        pool = Pool()
        pool.layout = "page_first"
        backing = torch.arange(1024, dtype=pool.dtype).reshape(2, 16, 2, 2, 8)
        pool.kv_buffer = backing[..., ::2]
        pool.get_data_page = lambda i: pool.kv_buffer[:, i:i + 4].contiguous().flatten()

        def restore(i, page):
            dst = pool.kv_buffer[:, i:i + 4]
            dst.copy_(page.reshape_as(dst))

        pool.set_from_flat_data_page = restore
        indices = torch.arange(12)
        before = backing.clone()
        db = self.backend(pool=pool, interface_v1=True)
        self.assertTrue(all(db.batch_set_v1(self.keys, indices)))
        pool.kv_buffer[:, :12].zero_()
        self.assertTrue(all(db.batch_get_v1(self.keys, indices)))
        self.assertTrue(torch.equal(backing, before))

    def test_ordered_updates_across_storage_limit(self):
        db = self.backend(storage_bytes=2 * 65536, interface_v1=True)
        a, b, c = self.keys
        indices = torch.arange(16)
        self.assertEqual(db.batch_set_v1([a, b, b, c], indices), [True] * 4)
        self.assertFalse(db.exists(a))
        self.assertTrue(torch.equal(db.get(b), self.pool.get_data_page(8)))
        self.assertTrue(torch.equal(db.get(c), self.pool.get_data_page(12)))
        self.assertEqual(db.batch_set_v1([a, "!", b], torch.arange(12)),
                         [True, False, True])
        self.assertTrue(torch.equal(db.get(a), self.pool.get_data_page(0)))
        self.assertTrue(torch.equal(db.get(b), self.pool.get_data_page(8)))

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
