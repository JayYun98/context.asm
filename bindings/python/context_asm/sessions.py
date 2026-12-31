"""Named checkpoints. One atomic head file points to native, paged generations."""
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import time

from . import Cache, Config, alignment

PAGE = 16384
LIMIT = 256 << 20
MAX_NAMES = 64
# A spare key lets us commit a replacement without overwriting any visible head.
_OPTIONS = Config(slots=MAX_NAMES + 1, record_limit=LIMIT, page_bytes=PAGE,
                  ram_bytes=4 << 20, storage_bytes=(MAX_NAMES + 1) * LIMIT)
_DOMAIN = hashlib.sha256(b"context.asm/named-heads/v1").digest()
_TRAILER = struct.Struct("<I8s")
_MAGIC = b"CTXSES01"
MAX_META = 1 << 20


class Busy(ValueError):
    pass


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        raise ValueError("use a session name of 1–64 letters, digits, dots, underscores or hyphens")
    return value


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pages(data):
    return (data[i:i + PAGE] for i in range(0, len(data), PAGE))


def _write(path, data):
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".new-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        d = os.open(path.parent, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(d)
        finally:
            os.close(d)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _tokens(meta):
    return meta["tokens"] if "tokens" in meta else len(meta.get("generated", []))


@dataclass(frozen=True)
class Checkpoint:
    state: bytes
    meta: dict

    def pack(self):
        info = _json(self.meta)
        if (not isinstance(self.state, bytes) or not self.state or len(info) > MAX_META
                or not isinstance(self.meta, dict) or self.meta.get("kind") not in ("decode", "slot")
                or not isinstance(self.meta.get("profile"), str)
                or not re.fullmatch(r"[a-f0-9]{64}", self.meta["profile"])
                or ("tokens" not in self.meta and not isinstance(self.meta.get("generated", []), list))
                or type(_tokens(self.meta)) is not int or _tokens(self.meta) < 0):
            raise ValueError("invalid engine state or profile")
        if len(info) + len(self.state) + _TRAILER.size > LIMIT - 84:
            raise ValueError("session exceeds native record limit")
        # Keep engine pages at stable offsets even when the token history grows.
        return self.state + info + _TRAILER.pack(len(info), _MAGIC)

    @classmethod
    def unpack(cls, blob):
        if len(blob) <= _TRAILER.size:
            raise ValueError("short checkpoint")
        size, magic = _TRAILER.unpack_from(blob, len(blob) - _TRAILER.size)
        offset = len(blob) - size - _TRAILER.size
        if magic != _MAGIC or not 0 < size <= MAX_META or offset <= 0:
            raise ValueError("invalid session envelope")
        value = cls(blob[:offset], json.loads(blob[offset:offset + size]))
        if value.pack() != blob:
            raise ValueError("noncanonical session envelope")
        return value


@contextmanager
def _locked(path, flags):
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, flags)
        yield
    finally:
        os.close(fd)


class Sessions:
    """One writer per name. Serialize only publication and access to the page catalog."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        s = self.root.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.geteuid() or s.st_mode & 0o077:
            raise ValueError("use an owned, private session directory (0700)")
        self.index = self.root / "heads.json"
        self.data = self.root / "pages"
        self.lock = self.root / "catalog.lock"

    def _read(self):
        try:
            raw = self.index.read_bytes()
        except FileNotFoundError:
            if self.data.exists():
                raise ValueError("missing session index; restore heads.json and pages together") from None
            return {}
        doc = json.loads(raw)
        heads = doc.get("heads") if isinstance(doc, dict) else None
        if (not isinstance(heads, dict) or len(heads) > MAX_NAMES
                or doc.get("sha256") != digest(_json(heads))):
            raise ValueError("damaged session index")
        if heads and not all((self.data / f).is_file() for f in ("ctx.index", "ctx.pages")):
            raise ValueError("missing session catalog or pages; restore heads.json and pages together")
        for name, ref in heads.items():
            _name(name)
            if (not isinstance(ref, dict) or type(ref.get("key")) is not int
                    or not 1 <= ref["key"] <= MAX_NAMES + 1
                    or type(ref.get("snapshot")) is not bool
                    or ref.get("kind") not in ("slot", "decode")
                    or type(ref.get("tokens")) is not int or ref["tokens"] < 0
                    or type(ref.get("bytes")) is not int or not 0 < ref["bytes"] <= LIMIT
                    or any(not isinstance(ref.get(k), str) or not re.fullmatch(r"[a-f0-9]{64}", ref[k])
                           for k in ("profile", "sha256"))):
                raise ValueError("invalid session reference")
        return heads

    def _publish(self, heads):
        _write(self.index, _json({"heads": heads, "sha256": digest(_json(heads))}))

    def _marker(self, name, kind):
        return self.root / (_name(name) + "." + kind)

    @contextmanager
    def writer(self, name):
        """Hold while running the engine. Locks disappear on process death."""
        fd = os.open(self._marker(name, "lease"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as e:
                raise Busy(f"{name} is busy") from e
            try:
                yield
            finally:
                self._marker(name, "live").unlink(missing_ok=True)
        finally:
            os.close(fd)

    def running(self, name):
        if not self._marker(name, "lease").exists():
            return False
        try:
            with _locked(self._marker(name, "lease"), fcntl.LOCK_SH | fcntl.LOCK_NB):
                return False
        except BlockingIOError:
            return True

    def start(self, name):
        self._marker(name, "stop").unlink(missing_ok=True)
        _write(self._marker(name, "run"), os.urandom(16).hex().encode())
        self.progress(name, 0)

    def seal(self, name, sha):
        epoch = self._marker(name, "run").read_text()
        _write(self._marker(name, "sealed"), (epoch + ":" + sha).encode())

    def progress(self, name, tokens):
        self._marker(name, "live").write_text(str(tokens))

    def stop_requested(self, name):
        return self._marker(name, "stop").is_file()

    def suspend(self, name):
        if not self.running(name):
            raise ValueError(f"{name} has no active writer")
        self._marker(name, "stop").touch(mode=0o600)

    def list(self):
        with _locked(self.lock, fcntl.LOCK_SH):
            heads = self._read()
        for file in self.root.glob("*.live"):
            name = file.stem
            if not self.running(name):
                continue
            item = heads.setdefault(name, {})
            item["running"] = True
            try:
                item["live_tokens"] = int(file.read_text())
            except (OSError, ValueError):
                pass
        return heads

    def _get(self, heads, name):
        ref = heads.get(_name(name))
        if ref is None:
            raise ValueError(f"unknown session: {name}")
        return ref

    @staticmethod
    def _blob(db, ref, *, packed=False):
        hit = db.match([ref["key"]], exact=True)
        if not hit:
            raise ValueError("session data missing")
        logical = alignment.unpack(hit.payload, PAGE)
        if digest(logical) != ref["sha256"]:
            raise ValueError("session data missing or damaged")
        return hit.payload if packed else logical

    @contextmanager
    def _catalog(self):
        with Cache.inspect(self.data) as db:
            if db.domain != _DOMAIN:
                raise ValueError("wrong session domain")
            yield db

    def verify(self):
        """Check published generations once each, without restoring an engine."""
        with _locked(self.lock, fcntl.LOCK_SH):
            if not self.index.is_file():
                raise ValueError("missing session index")
            heads = self._read()
            checked = {}
            total = 0
            if heads or (self.data / "ctx.index").exists():
                with self._catalog() as db:
                    total = db.metrics()["checkpoints"]
                    for ref in heads.values():
                        key = ref["key"]
                        if key not in checked:
                            blob = self._blob(db, ref)
                            meta = Checkpoint.unpack(blob).meta
                            checked[key] = (ref["sha256"], len(blob), meta["kind"],
                                            meta["profile"], _tokens(meta))
                            del blob, meta
                        if checked[key] != (ref["sha256"], ref["bytes"], ref["kind"],
                                            ref["profile"], ref["tokens"]):
                            raise ValueError("session reference disagrees with checkpoint")
            return {"verified": True, "heads": len(heads), "generations": len(checked),
                    "snapshots": sum(r["snapshot"] for r in heads.values()),
                    "unreferenced": total - len(checked)}

    def read(self, name):
        with _locked(self.lock, fcntl.LOCK_SH):
            ref = self._get(self._read(), name)
            with self._catalog() as db:
                return Checkpoint.unpack(self._blob(db, ref))

    def _save(self, name, item, *, replace=False, base=None):
        """Caller owns the per-name lease. The store cannot evict any named head."""
        _name(name)
        blob = item.pack()
        with _locked(self.lock, fcntl.LOCK_EX):
            heads = self._read()
            prev = heads.get(name)
            if prev and (not replace or prev["snapshot"]):
                raise ValueError(f"name already exists or is read-only: {name}")
            if prev and (prev["kind"] != item.meta["kind"] or prev["profile"] != item.meta["profile"]):
                raise ValueError("cannot replace an incompatible session")
            if not prev and len(heads) >= MAX_NAMES:
                raise ValueError("session store full")
            parent = self._get(heads, base) if base else prev
            used = {ref["key"] for ref in heads.values()}
            key = next(k for k in range(1, MAX_NAMES + 2) if k not in used)
            # Make an interrupted first publication distinguishable from a lost index.
            if not self.index.exists():
                self._publish({})
            with Cache(_DOMAIN, self.data, _OPTIONS) as db:
                if used and not all(db.key_sizes([k] for k in used)):
                    raise ValueError("session generation missing")
                if parent:
                    old = self._blob(db, parent, packed=True)
                    stored = alignment.pack(old, blob, PAGE, LIMIT - 84)
                    edits = [(i, stored[i:i + PAGE]) for i in range(0, len(stored), PAGE)
                             if old[i:i + PAGE] != stored[i:i + PAGE]]
                    db.fork([parent["key"]], [key], len(stored), edits)
                    dirty = len(edits)
                else:
                    stored = blob
                    db.put([key], blob)
                    dirty = (len(blob) + PAGE - 1) // PAGE
                metrics = db.metrics()
                if metrics["evictions"]:
                    raise RuntimeError("unexpected native eviction")
            ref = {"key": key, "sha256": digest(blob), "snapshot": False,
                   "kind": item.meta["kind"], "profile": item.meta["profile"],
                   "tokens": _tokens(item.meta),
                   "bytes": len(blob),
                   "updated_ns": time.time_ns()}
            heads[name] = ref
            self._publish(heads)
            return {**ref, "dirty_pages": dirty, "written_bytes": metrics["written_bytes"],
                    "packed_bytes": len(stored), "pages": (len(stored) + PAGE - 1) // PAGE}

    def save(self, name, item, *, replace=False):
        with self.writer(name):
            return self._save(name, item, replace=replace)

    def _alias(self, source, target, snapshot, replace):
        with self.writer(target), _locked(self.lock, fcntl.LOCK_EX):
            heads = self._read()
            origin = self._get(heads, source)
            if replace:
                dest = self._get(heads, target)
                if (dest["snapshot"] or not origin["snapshot"] or dest["kind"] != origin["kind"]
                        or dest["profile"] != origin["profile"]):
                    raise ValueError("rollback needs a compatible snapshot and a writable session")
            elif target in heads or len(heads) >= MAX_NAMES:
                raise ValueError("name already exists or session store full")
            with self._catalog() as db:
                self._blob(db, origin)
            heads[target] = {**origin, "snapshot": snapshot, "updated_ns": time.time_ns()}
            self._publish(heads)
            return heads[target]

    def snapshot(self, name, tag):
        return self._alias(name, tag, True, False)

    def checkout(self, name):
        with _locked(self.lock, fcntl.LOCK_EX):
            ref = self._get(self._read(), name)
            if ref["snapshot"] or ref["kind"] != "decode":
                raise ValueError("check out a writable decoder session")
            _write(self.root / "current", name.encode())

    def selected(self):
        try:
            return _name((self.root / "current").read_text())
        except FileNotFoundError:
            raise ValueError("specify a session or use checkout") from None

    def branch(self, source, name):
        return self._alias(source, name, False, False)

    def rollback(self, name, tag):
        return self._alias(tag, name, False, True)

    def delete(self, name):
        with self.writer(name):
            self._delete(name)

    def _delete(self, name):
        with _locked(self.lock, fcntl.LOCK_EX):
            heads = self._read()
            self._get(heads, name)
            del heads[name]
            self._publish(heads)
            current = self.root / "current"
            if current.exists() and current.read_text() == name:
                current.unlink()
            for suffix in ("live", "stop", "run", "sealed"):
                self._marker(name, suffix).unlink(missing_ok=True)

    def diff(self, source, target):
        with _locked(self.lock, fcntl.LOCK_SH):
            heads = self._read()
            with self._catalog() as db:
                a, b = [self._blob(db, self._get(heads, n)) for n in (source, target)]
        offsets = [i for i in range(0, max(len(a), len(b)), PAGE)
                   if a[i:i + PAGE] != b[i:i + PAGE]]
        return {"changed_pages": len(offsets), "page_bytes": PAGE, "offsets": offsets,
                "before": len(a), "after": len(b)}
