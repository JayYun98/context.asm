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

    def open(self):
        return Cache(self.domain, self.path, self.config)

    def put(self, cache, key, data):
        if len(data) != self.size:
            raise ValueError("wrong KV page length")
        tag = sha256(self.domain + key + data).digest()
        cache.put(struct.unpack("<8I", key), tag + data)

    def read(self, cache, key):
        hit = cache.match(struct.unpack("<8I", key), exact=True)
        if hit is None or len(hit.payload) != 32 + self.size:
            return None
        tag, data = hit.payload[:32], hit.payload[32:]
        if tag != sha256(self.domain + key + data).digest():
            return None
        return data
