"""One complete KV page per exact context.asm record."""
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

import torch
from context_asm import Cache, Config


def tensor_bytes(tensor):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def from_bytes(data, dtype):
    return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(dtype)


class Store:
    def __init__(self, options, model, layout, page_bytes):
        fields = [options.get("domain"), options.get("model_digest"), model]
        if not all(isinstance(s, str) and s.strip() for s in fields):
            raise ValueError("domain, model_digest and engine model name are required")
        if not re.fullmatch("[0-9a-f]{64}", options["model_digest"]):
            raise ValueError("model_digest must be a lowercase SHA-256 digest")
        if not options.get("path") or not Path(options["path"]).is_absolute():
            raise ValueError("path must be an absolute private directory")
        identity = json.dumps(["context-asm-kv-v1", fields, layout], sort_keys=True)
        self.domain = sha256(identity.encode()).digest()
        self.path = Path(options["path"]) / self.domain.hex()
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.size = page_bytes
        self.config = Config(slots=options.get("slots", 128), ram_bytes=0,
                             storage_bytes=options.get("storage_bytes", 1 << 30),
                             record_limit=page_bytes + 80 + 32 + 32)
        self.config.native()
        usable = self.config.storage_bytes // self.config.page_bytes * self.config.page_bytes
        if page_bytes <= 0 or page_bytes + 32 > usable:
            raise ValueError("one KV page must fit in storage")
        unit = self.config.page_bytes
        rounded = (page_bytes + 32 + unit - 1) // unit * unit
        self.batch_limit = max(1, min(128, self.config.slots, usable // rounded,
                                      (128 << 20) // max(rounded, self.config.record_limit)))

    def open(self):
        return Cache(self.domain, self.path, self.config)

    def _tag(self, key, data):
        digest = sha256(self.domain + key)
        digest.update(data)
        return digest.digest()

    def record(self, key, data):
        if len(data) != self.size:
            raise ValueError("wrong KV page length")
        return struct.unpack("<8I", key), self._tag(key, data) + data

    def put(self, cache, key, data):
        cache.put(*self.record(key, data))

    def write(self, cache, records, limit):
        def commit(chunk):
            if len(chunk) > 1:
                try:
                    cache.put_many(chunk.items())
                    return
                except NotImplementedError:
                    pass  # Original ABI 1 library.
            for ids, payload in chunk.items():
                cache.put(ids, payload)

        chunk = {}
        for ids, payload in records:
            if ids in chunk:
                commit(chunk)
                chunk.clear()
            chunk[ids] = payload
            if len(chunk) == limit:
                commit(chunk)
                chunk.clear()
        if chunk:
            commit(chunk)

    def prefix(self, cache, keys):
        """Return a candidate prefix without loading any page bodies."""
        def ids():
            for key in keys:
                if key is None:
                    return
                yield struct.unpack("<8I", key)

        count = 0
        for size in cache.key_sizes(ids()):
            if size != 32 + self.size:
                break
            count += 1
        return count

    def lookup(self, cache, key):
        return cache.match(struct.unpack("<8I", key), exact=True)

    def verified(self, key, hit):
        if hit is None or len(hit.payload) != 32 + self.size:
            return None
        data = memoryview(hit.payload)[32:]
        if hit.payload[:32] != self._tag(key, data):
            return None
        return data

    def read(self, cache, key):
        data = self.verified(key, self.lookup(cache, key))
        return None if data is None else data.tobytes()
