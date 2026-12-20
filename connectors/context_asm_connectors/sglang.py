"""SGLang 0.5.6 dynamic HiCache backend."""
import logging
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
        super().register_mem_pool_host(pool)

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

    def _write(self, keys, values):
        result = [False] * len(keys)
        try:
            with self.lock, self.store.open() as db:
                for i, (key, value) in enumerate(zip(keys, values)):
                    digest = _digest(key)
                    if digest is not None and self._valid(value):
                        self.store.put(db, digest, tensor_bytes(value))
                        result[i] = True
        except OSError as exc:
            log.warning("HiCache save failed: %s", exc)
            return [False] * len(keys)
        return result

    def exists(self, key):
        return self.batch_exists([key]) == 1

    def batch_exists(self, keys, extra_info=None):
        try:
            with self.lock, self.store.open() as db:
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

    @torch.inference_mode()
    def batch_get_v1(self, keys, host_indices, extra_info=None):
        offsets = self._offsets(keys, host_indices)
        if offsets is None:
            return [False] * len(keys)
        pages = self.batch_get(keys)
        for offset, page in zip(offsets, pages):
            if page is not None:
                self.mem_pool_host.set_from_flat_data_page(offset, page)
        return [page is not None for page in pages]

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        offsets = self._offsets(keys, host_indices)
        if offsets is None:
            return [False] * len(keys)
        return self._write(keys, (self.mem_pool_host.get_data_page(i) for i in offsets))

    def clear(self):
        with self.lock, self.store.open() as db:
            for key, _ in db.entries():
                db.put(key, b"\x00")
        return True
