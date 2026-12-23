"""SGLang 0.5.6 dynamic HiCache backend."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import logging
import os
from threading import Lock

import torch
from sglang import __version__ as sglang_version
from sglang.srt.mem_cache.hicache_storage import HiCacheStorage

from ._store import Store, from_bytes, tensor_bytes

log = logging.getLogger(__name__)


def _digest(key):
    if not isinstance(key, str) or len(key) != 64:
        return None
    try:
        digest = bytes.fromhex(key)
    except ValueError:
        return None
    return digest if digest.hex() == key else None


class ContextAsmStorage(HiCacheStorage):
    def __init__(self, storage_config, kwargs=None):
        if sglang_version.split("+")[0] != "0.5.6":
            raise ValueError("ContextAsmStorage requires SGLang 0.5.6")
        self.config = storage_config
        self.lock = Lock()

    def register_mem_pool_host(self, mem_pool_host):
        pool = mem_pool_host
        cfg = self.config
        if not 0 <= cfg.tp_rank < cfg.tp_size or (cfg.is_mla_model and cfg.tp_size != 1):
            raise ValueError("invalid rank or unsupported distributed MLA")
        layouts = {"layer_first", "page_first", "page_first_direct"}
        if not cfg.is_mla_model:
            layouts.add("page_head")
        if pool.layout not in layouts or pool.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("unsupported host layout or KV dtype")
        dims = ((pool.kv_lora_rank, pool.qk_rope_head_dim) if cfg.is_mla_model
                else (pool.head_num, pool.head_dim))
        layout = ["sglang-0.5.6", cfg.tp_rank, cfg.tp_size, cfg.is_mla_model,
                  pool.layout, pool.page_size, pool.start_layer, pool.end_layer,
                  pool.layer_num, dims, str(pool.dtype)]
        sample = pool.get_dummy_flat_data_page()
        width = sum(dims) if cfg.is_mla_model else 2 * pool.head_num * pool.head_dim
        if (sample.shape != (pool.layer_num * pool.page_size * width,)
                or sample.dtype != pool.dtype or sample.device.type != "cpu"):
            raise ValueError("expected flat CPU KV pages")
        self.shape = sample.shape
        self.store = Store(cfg.extra_config, cfg.model_name, layout, sample.nbytes)
        cpus = len(os.sched_getaffinity(0))
        default_workers = min(4, cpus)
        if (cpus >= 4 and cfg.extra_config.get("interface_v1")
                and not cfg.is_mla_model and pool.layout == "page_first"):
            default_workers = min(5, cpus - 1)
        self.hash_workers = cfg.extra_config.get("hash_workers", default_workers)
        if type(self.hash_workers) is not int or not 1 <= self.hash_workers <= 8:
            raise ValueError("hash_workers must be an integer from 1 to 8")
        batch_pages = cfg.extra_config.get("batch_pages", 16)
        if type(batch_pages) is not int or not 1 <= batch_pages <= 128:
            raise ValueError("batch_pages must be an integer from 1 to 128")
        self.batch_pages = min(batch_pages, self.store.batch_limit)
        super().register_mem_pool_host(pool)

    def _pipeline(self, fn, pairs, count, writing=False):
        # Only owned bytes leave the handle's thread. Preserve input order and
        # bound the number of pages waiting to be verified or published.
        workers = min(self.hash_workers, count, self.store.batch_limit)
        if workers < 2 or self.store.size < 65536:
            for pair in pairs:
                yield fn(*pair)
            return
        pending = deque()
        depth = min(2 * workers, self.store.batch_limit)
        if writing and self.batch_pages < count:
            # Hash the next group while the owner publishes the current one.
            room = self.store.batch_limit - self.batch_pages
            depth = max(depth, min(self.batch_pages, room))
        pairs = iter(pairs)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for pair in pairs:
                try:
                    pending.append(executor.submit(fn, *pair))
                except RuntimeError as exc:
                    # Drain earlier results before retrying this pure hash.
                    log.warning("HiCache hash worker unavailable; continuing serially: %s", exc)
                    pairs = chain((pair,), pairs)
                    break
                if len(pending) == depth:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        for pair in pairs:
            yield fn(*pair)

    def _valid(self, tensor):
        return (isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu"
                and tensor.shape == self.shape and tensor.dtype == self.mem_pool_host.dtype
                and tensor.is_contiguous())

    def get(self, key, target_location=None, target_sizes=None):
        targets = None if target_location is None else [target_location]
        return self.batch_get([key], targets, target_sizes)[0]

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        result = [None] * len(keys)
        if target_sizes is not None or (target_locations is not None
                                        and len(target_locations) != len(keys)):
            return result
        try:
            with self.lock, self.store.open() as db:
                for i, key in enumerate(keys):
                    digest = _digest(key)
                    target = None if target_locations is None else target_locations[i]
                    if digest is None or (target is not None and not self._valid(target)):
                        continue
                    data = self.store.read(db, digest)
                    if data is not None:
                        page = from_bytes(data, self.mem_pool_host.dtype)
                        result[i] = page if target is None else target.copy_(page)
        except OSError as exc:
            log.warning("HiCache lookup failed: %s", exc)
        return result

    def set(self, key, value=None, target_location=None, target_sizes=None):
        return self.batch_set([key], [value], target_location, target_sizes)

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None):
        if (target_locations is not None or target_sizes is not None or values is None
                or len(keys) != len(values)):
            return False
        return all(self._write(keys, values))

    def _write(self, keys, values, *, host_offsets=False):
        result = [False] * len(keys)

        def pages():
            pool = self.mem_pool_host
            planes = self._page_planes() if host_offsets else None
            for i, (key, value) in enumerate(zip(keys, values)):
                digest = _digest(key)
                if digest is None:
                    continue
                if planes is not None:
                    data = b"".join(planes[:, value // pool.page_size])
                else:
                    if host_offsets:
                        value = pool.get_data_page(value)
                    if not self._valid(value):
                        continue
                    data = tensor_bytes(value)
                yield digest, data
                result[i] = True

        try:
            with self.lock, self.store.open() as db:
                records = self._pipeline(self.store.record, pages(), len(keys), writing=True)
                self.store.write(db, records, self.batch_pages)
        except OSError as exc:
            log.warning("HiCache save failed: %s", exc)
            return [False] * len(keys)
        return result

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def batch_exists(self, keys, extra_info=None):
        try:
            with self.lock, self.store.open() as db:
                # The v1 controller probes before fetching. Only a checked
                # fetch counts as a completed page; standalone probes stay strict.
                if extra_info is not None and self.config.extra_config.get("interface_v1"):
                    return self.store.prefix(db, map(_digest, keys))
                for i, key in enumerate(keys):
                    digest = _digest(key)
                    if digest is None or self.store.read(db, digest) is None:
                        return i
                return len(keys)
        except OSError as exc:
            log.warning("HiCache probe failed: %s", exc)
            return 0

    def _offsets(self, keys, indices):
        pool = self.mem_pool_host
        size = pool.page_size
        if (indices.dtype not in (torch.int32, torch.int64)
                or indices.shape != (len(keys) * size,)):
            return None
        offsets = []
        for row in indices.reshape(len(keys), size).tolist():
            start = row[0]
            if (start < 0 or start % size or start + size > pool.size
                    or row != list(range(start, start + size))):
                return None
            offsets.append(start)
        return offsets if len(set(offsets)) == len(keys) else None

    def _page_planes(self):
        """View this batch's MHA host storage as [K/V, page, byte]."""
        pool = self.mem_pool_host
        if self.config.is_mla_model or pool.layout != "page_first":
            return None
        buf = getattr(pool, "kv_buffer", None)
        if (not isinstance(buf, torch.Tensor) or buf.dtype != pool.dtype
                or buf.device.type != "cpu" or buf.requires_grad or not buf.is_contiguous()
                or buf.shape != (2, pool.size, pool.layer_num, pool.head_num, pool.head_dim)
                or buf.stride(-1) != 1 or buf.is_neg() or pool.size % pool.page_size):
            return None
        return buf.view(torch.uint8).numpy().reshape(2, pool.size // pool.page_size,
                                                     self.store.size // 2)

    @torch.inference_mode()
    def batch_get_v1(self, keys, host_indices, extra_info=None):
        offsets = self._offsets(keys, host_indices)
        if offsets is None:
            return [False] * len(keys)

        def hits(db):
            for digest in map(_digest, keys):
                yield digest, None if digest is None else self.store.lookup(db, digest)

        result = [False] * len(keys)
        try:
            with self.lock, self.store.open() as db:
                planes = self._page_planes()
                verified = self._pipeline(self.store.verified, hits(db), len(keys))
                for i, data in enumerate(verified):
                    if data is None:
                        continue
                    if planes is None:
                        page = from_bytes(data, self.mem_pool_host.dtype)
                        self.mem_pool_host.set_from_flat_data_page(offsets[i], page)
                    else:
                        dest = planes[:, offsets[i] // self.mem_pool_host.page_size]
                        dest[:] = data.cast("B", shape=dest.shape)
                    result[i] = True
        except OSError as exc:
            log.warning("HiCache lookup failed: %s", exc)
        return result

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        offsets = self._offsets(keys, host_indices)
        if offsets is None:
            return [False] * len(keys)
        return self._write(keys, offsets, host_offsets=True)

    def clear(self):
        with self.lock, self.store.open() as db:
            self.store.write(db, ((key, b"\x00") for key, _ in db.entries()), self.batch_pages)
        return True
