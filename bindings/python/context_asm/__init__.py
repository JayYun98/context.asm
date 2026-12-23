"""Owned, copy-out Python binding for context.asm. One owner thread per handle."""
import ctypes as C
from dataclasses import dataclass
import errno
import mmap
import os
from pathlib import Path
import struct
import threading
from typing import Tuple

from . import _native as N

MAX_RECORD = 0x7FFFF000
MAX_TOKENS = 1048576
TIERS = ("miss", "ram", "file", "device", "mixed")
MODES = ("auto", "worker", "ring")


def _number(value, high=(1 << 64) - 1, low=0):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"expected an integer in {low}..{high}")
    return value


def _ids(values):
    values = tuple(values)
    _number(len(values), MAX_TOKENS, 1)
    return (N.U32 * len(values))(*(_number(v, 0xFFFFFFFF) for v in values))


def _data(value):
    if not isinstance(value, bytes) or not value:
        raise ValueError("expected nonempty bytes")
    return value


def _check(status):
    if status < 0:
        raise OSError(-status, os.strerror(-status))
    return status


def _directory(path):
    return os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)


@dataclass(frozen=True)
class Config:
    slots: int = 8
    record_limit: int = 128 << 20
    page_bytes: int = 65536
    ram_bytes: int = 64 << 20
    storage_bytes: int = 512 << 20
    io: str = "auto"

    def native(self):
        page = _number(self.page_bytes, 1 << 20, 4096)
        if page & (page - 1):
            raise ValueError("page_bytes must be a power of two")
        ram, disk = _number(self.ram_bytes), _number(self.storage_bytes)
        if (disk and disk < page) or max(ram, disk) < page:
            raise ValueError("capacity must hold at least one page")
        return N.Options(_number(self.slots, 1024, 1), _number(self.record_limit, MAX_RECORD, 85),
                         page, ram, disk, MODES.index(self.io))


@dataclass(frozen=True)
class Hit:
    tokens: int
    payload: bytes
    tier: str


@dataclass(frozen=True)
class Append:
    """Keep parent_bytes, optionally appending new rows."""
    parent_bytes: int
    data: bytes = b""


@dataclass(frozen=True)
class Replace:
    """Exchange parent_bytes for a complete new region."""
    parent_bytes: int
    data: bytes


@dataclass(frozen=True)
class PrefixPlan:
    tokens: int
    restore: int
    total: int
    cold: int

    def should_save(self, *, expected_hits, restore_cost, write_cost, retention_cost=0):
        """Price a new full cut against this plan for the same input."""
        savings = self.total - _number(restore_cost)
        return savings * _number(expected_hits) > _number(write_cost) + _number(retention_cost)


@dataclass(frozen=True)
class Record:
    domain: bytes
    ids: Tuple[int, ...]
    payload: bytes

    @classmethod
    def decode(cls, data):
        """Validate the complete portable envelope with the NASM decoder."""
        _number(len(_data(data)), MAX_RECORD, 85)
        domain = data[32:64]
        lib = N.library()
        cache = lib.cc_create(1, len(data), N.Domain.from_buffer_copy(domain))
        if not cache:
            raise MemoryError("could not allocate v1 decoder")
        try:
            if not lib.cc_import(cache, data, len(data)):
                raise ValueError("invalid CTXASM01 header, length or checksum")
            n = struct.unpack_from("<Q", data, 16)[0]
            return cls(domain, struct.unpack_from(f"<{n}I", data, 80), data[80 + n * 4:])
        finally:
            lib.cc_destroy(cache)

class Cache:
    """Explicitly close or use a with block. Data returned by match is always owned."""
    _ptr = None
    _fd = -1
    generation = None

    def __init__(self, domain: bytes, path=None, config=Config()):
        if len(_data(domain)) != 32:
            raise ValueError("domain must be 32 bytes")
        if path is not None and not config.storage_bytes:
            raise ValueError("path requires storage_bytes")
        self._start(domain, config)
        opts = config.native()
        self._ptr = self._lib.cc_create_paged(C.byref(opts), N.Domain.from_buffer_copy(domain))
        if not self._ptr:
            raise MemoryError("could not allocate paged cache")
        if path is not None:
            try:
                Path(path).mkdir(mode=0o700, exist_ok=True)
                self._fd = _directory(path)
                if not self._lib.cc_bind(self._ptr, self._fd, config.slots):
                    _check(self._lib.cc_status(self._ptr) or -errno.EIO)
            except BaseException:
                self.close()
                raise

    def _start(self, domain, config):
        self._lib = N.library()
        self._owner = (os.getpid(), threading.current_thread())
        self.domain, self.config = domain, config

    @classmethod
    def inspect(cls, path):
        """Open an offline catalog without creating or changing any files."""
        self = cls.__new__(cls)
        lib, meta, ptr = N.library(), N.Catalog(), N.Ptr()
        fd = _directory(path)
        try:
            _check(lib.cc_open_catalog(fd, C.byref(meta), C.byref(ptr)))
        finally:
            os.close(fd)
        opt = meta.options
        self._start(bytes(meta.domain), Config(opt.slots, opt.record_limit, opt.page_bytes,
                                               0, opt.storage_bytes))
        self._ptr = ptr.value
        self.generation = meta.generation
        return self

    def _handle(self):
        if not self._ptr:
            raise RuntimeError("cache is closed")
        if self._owner != (os.getpid(), threading.current_thread()):
            raise RuntimeError("use the creating process and thread")
        return self._ptr

    def close(self):
        if self._ptr:
            handle = self._handle()
            self._ptr = None
            try:
                _check(self._lib.cc_destroy(handle))
            finally:
                if self._fd >= 0:
                    os.close(self._fd)
                    self._fd = -1

    def __enter__(self):
        self._handle()
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        if self._ptr and self._owner[0] == os.getpid():
            self._lib.cc_destroy(self._ptr)
            if self._fd >= 0:
                os.close(self._fd)

    def metrics(self):
        m = N.Metrics()
        _check(self._lib.cc_metrics_read(self._handle(), C.byref(m)))
        return {k: getattr(m, k) for k, _ in m._fields_}

    def entries(self):
        """Return (IDs, payload length) pairs; transient peer imports are excluded."""
        key, size = N.Span(), N.U64()
        out = []
        for index in range(self.metrics()["checkpoints"]):
            _check(self._lib.cc_key_at(self._handle(), index, C.byref(key), C.byref(size)))
            out.append((tuple(key.ids[:key.count]), size.value))
        return out

    def put(self, ids, payload: bytes):
        key = _ids(ids)
        _number(80 + 4 * len(key) + len(_data(payload)), self.config.record_limit)
        handle = self._handle()
        if not self._lib.cc_put(handle, key, len(key), payload, len(payload)):
            _check(self._lib.cc_status(handle) or -errno.ENOSPC)
        _check(self._lib.cc_status(handle))

    def key_sizes(self, keys):
        """Yield committed exact sizes (0 = absent) without verifying payloads."""
        lookup = getattr(self._lib, "cc_key_size", None)
        revision = None
        for ids in keys:
            key = _ids(ids)
            handle = self._handle()
            if lookup:
                yield _check(lookup(handle, N.Span(key, len(key))))
            else:
                # ABI 1 increments captures on publication and evictions on
                # removal. The owner can change the catalog between yields.
                stats = self.metrics()
                current = stats["captures"], stats["evictions"]
                if revision != current:
                    fallback = dict(self.entries())
                    revision = current
                yield fallback.get(tuple(key), 0)

    def put_many(self, items):
        """Publish a sequence of distinct (IDs, bytes) pairs in one file generation."""
        if not hasattr(self._lib, "cc_put_many"):
            raise NotImplementedError("this library lacks cc_put_many")
        count = _number(len(items), 128, 1)
        batch = (N.PutItem * count)()
        for i, (ids, payload) in enumerate(items):
            key = _ids(ids)
            _number(80 + 4 * len(key) + len(_data(payload)), self.config.record_limit)
            # ctypes retains the ID arrays and bytes, including embedded NULs.
            batch[i] = N.PutItem(N.Span(key, len(key)), payload, len(payload))
        handle = self._handle()
        _check(self._lib.cc_put_many(handle, batch, count))
        _check(self._lib.cc_status(handle))

    def set_costs(self, *, ram, file, token, device=0):
        """Set per-page prices and a positive prefill cost per token."""
        if not hasattr(self._lib, "cc_tier_plan_prefix"):
            raise NotImplementedError("this library lacks cc_tier_plan_prefix")
        costs = N.Costs(_number(ram), _number(device), _number(file), _number(token, low=1))
        _check(self._lib.cc_tier_set_costs(self._handle(), C.byref(costs)))

    def plan_prefix(self, ids, *, limit=None, alignment=1):
        """Compare complete aligned checkpoints with cold prefill, without reading bodies."""
        if not hasattr(self._lib, "cc_tier_plan_prefix"):
            raise NotImplementedError("this library lacks cc_tier_plan_prefix")
        key, plan = _ids(ids), N.PrefixPlan()
        cap = len(key) if limit is None else _number(limit, len(key))
        _check(self._lib.cc_tier_plan_prefix(self._handle(), N.Span(key, len(key)), cap,
                                             _number(alignment, low=1), C.byref(plan)))
        return PrefixPlan(plan.tokens, plan.restore, plan.total, plan.cold)

    def match(self, ids, *, exact=False):
        """Find the longest prefix, or require a complete key for saved logits."""
        if type(exact) is not bool:
            raise ValueError("exact must be a boolean")
        key, ptr = _ids(ids), N.Ptr()
        handle = self._handle()
        read = self._lib.cc_borrow_exact if exact else self._lib.cc_borrow
        result = read(handle, key, len(key), C.byref(ptr))
        if not result.tokens:
            return None
        return Hit(result.tokens, C.string_at(ptr, result.bytes), TIERS[self._lib.cc_tier(handle)])

    def capture_regions(self, parent, child, regions):
        """Describe the full parent in order; the child IDs must strictly extend it."""
        capture = getattr(self._lib, "cc_capture_regions", None)
        if capture is None:
            raise NotImplementedError("this library lacks cc_capture_regions")
        old, new = _ids(parent), _ids(child)
        rows = []
        offset = 0
        for item in regions:
            if type(item) not in (Append, Replace):
                raise TypeError("expected Append or Replace")
            data = item.data
            append = type(item) is Append
            if type(data) is not bytes or (not append and not data):
                raise ValueError("expected bytes; only Append accepts an empty payload")
            size = _number(item.parent_bytes, MAX_RECORD - offset, 1)
            rows.append(N.Region(1 if append else 2, offset, size, data, len(data)))
            offset += size
        if not rows:
            raise ValueError("empty region list")
        # ctypes retains the source bytes, including embedded NULs. Take the
        # handle only after consuming all caller-supplied iterables.
        batch = (N.Region * len(rows))(*rows)
        handle = self._handle()
        _check(capture(handle, N.Span(old, len(old)), N.Span(new, len(new)), batch, len(rows)))
        _check(self._lib.cc_status(handle))

    def fork(self, base, target, length, edits=()):
        """Apply ordered, non-overlapping (byte offset, bytes) pairs."""
        old, new = _ids(base), _ids(target)
        length = _number(length, self.config.record_limit, 1)
        rows = [(_number(offset), _data(data)) for offset, data in edits]
        buffers = [C.c_char_p(data) for _, data in rows]
        patches = (N.Edit * len(rows))(*(N.Edit(offset, len(data), C.cast(buf, N.Ptr))
                   for (offset, data), buf in zip(rows, buffers)))
        handle = self._handle()
        _check(self._lib.cc_fork(handle, N.Span(old, len(old)), N.Span(new, len(new)),
                                 length, patches, len(rows)))
        _check(self._lib.cc_status(handle))

    def export(self, ids, *, exact=False):
        key = _ids(ids)
        with mmap.mmap(-1, self.config.record_limit) as buf:
            addr = C.addressof(C.c_char.from_buffer(buf))
            result = self._lib.cc_export(self._handle(), key, len(key), addr, len(buf))
            if not result.tokens or (exact and result.tokens != len(key)):
                return None
            return buf[:result.bytes]

    def import_record(self, data, *, persist=False):
        rec = Record.decode(data)
        if rec.domain != self.domain:
            raise ValueError("incompatible domain")
        handle = self._handle()
        if not self._lib.cc_import(handle, data, len(data)):
            _check(self._lib.cc_status(handle) or -errno.ENOSPC)
        if persist:
            self.flush(rec.ids)

    def flush(self, ids):
        key = _ids(ids)
        _check(self._lib.cc_flush(self._handle(), key, len(key)))

    def prefetch(self, ids):
        key = _ids(ids)
        return bool(self._lib.cc_prefetch(self._handle(), key, len(key)))

    def submit(self, ids, *, exact=False):
        if type(exact) is not bool:
            raise ValueError("exact must be a boolean")
        key = _ids(ids)
        read = self._lib.cc_submit_exact if exact else self._lib.cc_submit
        return bool(read(self._handle(), key, len(key)))

    def complete(self, wait=True):
        """Return promoted tokens, zero if idle/discarded, None if pending."""
        n = self._lib.cc_complete(self._handle(), int(bool(wait)))
        return None if n == -errno.EAGAIN else _check(n)

    def serve(self, sock):
        """Serve one request on a caller-owned blocking socket with a timeout."""
        status = self._lib.cc_serve(self._handle(), sock.fileno())
        if status < 0:
            raise OSError("peer request failed")
        return bool(status)

    def fetch(self, sock, ids):
        """Stage one response. Call flush explicitly to persist it."""
        key = _ids(ids)
        n = self._lib.cc_fetch(self._handle(), sock.fileno(), key, len(key))
        if n < 0:
            raise OSError("peer fetch failed")
        return n
