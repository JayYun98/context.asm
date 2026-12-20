"""Build the trusted range index at the publisher, from complete GGUF shards."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_BLOCK = 32 << 20
PACKER_SHA256 = "82f278f3a6769552d7edc68d00471b3dd41e2fc9607fa72cbfe935703b6659bc"
EXPERT = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight")


@dataclass(frozen=True)
class Region:
    kind: str
    start: int
    end: int
    block: int
    tensor: str = ""

    def count(self):
        return (self.end - self.start + self.block - 1) // self.block


@dataclass(frozen=True)
class Shard:
    name: str
    size: int
    sha256: str
    regions: tuple[Region, ...]
    digests: str | dict[str, str]

    def digest(self, index):
        if isinstance(self.digests, dict):
            if str(index) not in self.digests:
                raise ValueError(f"outside pinned replay: {self.name} block {index}")
            return self.digests[str(index)]
        return self.digests[index * 64:(index + 1) * 64]


@dataclass(frozen=True)
class Manifest:
    revision: str
    shards: tuple[Shard, ...]
    version: int = 1

    def validate(self):
        if type(self.version) is not int or self.version not in (1, 2) or not re.fullmatch("[0-9a-f]{40}", self.revision):
            raise ValueError("expected a supported manifest and full revision")
        names = [s.name for s in self.shards]
        if not names or names != sorted(set(names)):
            raise ValueError("expected sorted unique shards")
        for s in self.shards:
            if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.gguf", s.name):
                raise ValueError("invalid shard name")
            if type(s.size) is not int or not 0 < s.size < 2**63 or not re.fullmatch("[0-9a-f]{64}", s.sha256):
                raise ValueError("invalid size or shard SHA-256")
            pos = count = 0
            for r in s.regions:
                if (any(type(v) is not int for v in (r.start, r.end, r.block))
                        or not (pos == r.start < r.end <= s.size and 0 < r.block <= MAX_BLOCK)
                        or r.kind not in ("dense", "expert", "engram")
                        or (not pos and r.kind != "dense")
                        or (r.kind == "expert" and (not EXPERT.fullmatch(r.tensor)
                                                   or (r.end - r.start) % r.block))):
                    raise ValueError("invalid GGUF coverage")
                pos = r.end
                count += r.count()
            if pos != s.size:
                raise ValueError("incomplete shard layout")
            if self.version == 2:
                # Restricted replays pin individual rows. Absence is never permission to fetch.
                if not isinstance(s.digests, dict) or not s.digests:
                    raise ValueError("missing replay digests")
                for key, val in s.digests.items():
                    if (not re.fullmatch(r"0|[1-9][0-9]{0,18}", key) or int(key) >= count
                            or not re.fullmatch("[0-9a-f]{64}", val)):
                        raise ValueError("invalid replay digest")
                off = 0
                for r in s.regions:
                    if r.kind == "dense":
                        if r.count() > len(s.digests):
                            raise ValueError("missing dense digests")
                        for j in range(r.count()):
                            s.digest(off + j)
                    off += r.count()
            elif not isinstance(s.digests, str) or len(s.digests) != 64 * count or not re.fullmatch("[0-9a-f]+", s.digests):
                raise ValueError("incomplete GGUF digest index")

    @classmethod
    def load(cls, path, revision, pin):
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("manifest SHA-256 mismatch")
        obj = json.loads(data)
        if set(obj) != {"version", "revision", "shards"}:
            raise ValueError("invalid manifest schema")
        if obj["revision"] != revision:
            raise ValueError("manifest revision mismatch")
        shards = []
        for s in obj.pop("shards"):
            regions = tuple(Region(**r) for r in s.pop("regions"))
            shards.append(Shard(regions=regions, **s))
        manifest = cls(shards=tuple(shards), **obj)
        manifest.validate()
        return manifest


def parser(maya):
    source = maya / "tools/ds4/pack_gguf.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != PACKER_SHA256:
        raise ValueError("expected Maya e625ac9 pack_gguf.py")
    spec = importlib.util.spec_from_file_location("pack_gguf", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def layout(pack, path, size, *, replay=False):
    gguf = pack.Gguf(path)
    pos = dense = 0
    if replay:
        dense = min(gguf.data_start, size)
        yield Region("dense", 0, dense, MAX_BLOCK)
    for name, typ, dims, off in sorted(gguf.tensors, key=lambda t: t[3]):
        _, per, width = pack.TYPES[typ]
        start = gguf.data_start + off
        end = start + math.prod(dims) // per * width
        if not dims or min(dims) < 1 or dims[0] % per or not pos <= start < end <= size:
            raise ValueError(f"invalid GGUF tensor {name}")
        pos = end
        if EXPERT.fullmatch(name) and len(dims) == 3:
            kind, block = "expert", (end - start) // dims[2]
        elif (name == "per_layer_token_embd.weight" or name.endswith(".engram_embd.weight")) and len(dims) == 2:
            kind, block = "engram", (end - start) // dims[1] * (1 if replay else 1024)
        elif "_exps." in name or "engram_embd." in name or "per_layer_token_embd." in name:
            raise ValueError(f"unsupported layout {name}")
        else:
            continue
        if dense < start:
            yield Region("dense", dense, start, MAX_BLOCK)
        yield Region(kind, start, end, block, name)
        dense = end
    if replay and dense < pos < size:
        yield Region("dense", dense, pos, MAX_BLOCK)
        dense = pos
    if dense < size:
        yield Region("dense", dense, size, MAX_BLOCK)


def publish(maya: Path, weights: Path, sums: Path, revision: str, output: Path):
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("expected full revision")
    pack = parser(maya)
    expected = {}
    for line in sums.read_text().splitlines():
        digest, name = line.split()
        if name in expected:
            raise ValueError("duplicate checksum entry")
        expected[name] = digest
    paths = sorted(weights.glob("*.gguf"))
    if [p.name for p in paths] != sorted(expected):
        raise ValueError("GGUF set differs from SHA256SUMS")
    shards = []
    for path in paths:
        size = path.stat().st_size
        regions = tuple(layout(pack, path, size))
        whole = hashlib.sha256()
        hashes = bytearray()
        with path.open("rb") as f:
            for r in regions:
                if not 0 < r.block <= MAX_BLOCK:
                    raise ValueError("unsupported block size")
                for start in range(r.start, r.end, r.block):
                    data = f.read(min(r.block, r.end - start))
                    whole.update(data)
                    hashes.extend(hashlib.sha256(data).digest())
        if whole.hexdigest() != expected[path.name] or path.stat().st_size != size:
            raise ValueError(f"shard SHA-256 mismatch: {path.name}")
        shards.append(Shard(path.name, size, whole.hexdigest(), regions, hashes.hex()))
    manifest = Manifest(revision, tuple(shards))
    manifest.validate()
    data = json.dumps(asdict(manifest), separators=(",", ":")).encode()
    with output.open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()
