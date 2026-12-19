"""Offline operations: no second catalog parser, no in-place upgrades."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile

from context_asm import Cache, Config, MAX_RECORD, Record


def _read(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not 85 <= st.st_size <= MAX_RECORD:
            raise ValueError(f"{path.name}: expected a regular checkpoint file")
        data = stream.read(st.st_size + 1)
        if len(data) != st.st_size:
            raise ValueError(f"{path.name}: size changed during read")
        return data


def _source(path):
    if path.is_symlink():
        raise ValueError("expected a real file or directory, not a symlink")
    if not path.is_dir():
        return [path]
    names = list(path.iterdir())
    items = sorted(p for p in names if re.fullmatch(r"ctx-[0-9a-f]{8}", p.name))
    if any(p.name in ("ctx.pages", "ctx.index") for p in names):
        if items:
            raise ValueError("mixed v1 and paged directory; separate the two stores")
        return None
    if not items or len(items) > 1024:
        raise ValueError("expected 1..1024 v1 records or a paged directory")
    return items


def scan(path, *, verify, include_ids=False, consume=None):
    """Read each exact key under one native catalog lock; at most one export at a time."""
    inputs = _source(path)
    report = {"format": "CTXPG001" if inputs is None else "CTXASM01",
              "entries": [], "logical_bytes": 0, "verified": bool(verify)}
    keys = set()

    def entry(domain, ids, n, raw):
        if report.setdefault("domain", domain.hex()) != domain.hex():
            raise ValueError("multiple cache domains in one source")
        if ids in keys:
            raise ValueError("duplicate checkpoint key")
        keys.add(ids)
        item = {"index": len(keys) - 1, "tokens": len(ids), "bytes": n}
        if include_ids:
            item["ids"] = ids
        if verify:
            if raw is None:
                raise ValueError(f"entry {item['index']}: unreadable or damaged pages")
            record = Record.decode(raw)
            if record.ids != ids or record.domain != domain or len(record.payload) != n:
                raise ValueError(f"entry {item['index']}: expected an exact key and payload")
            item["sha256"] = hashlib.sha256(raw).hexdigest()
            if consume:
                consume(item["index"], record, raw)
        report["entries"].append(item)
        report["logical_bytes"] += n

    if inputs is None:
        with Cache.inspect(path) as reader:
            m = reader.metrics()
            # Hold the catalog lock while sampling both files. A replacement
            # may leave a gap or retired extents above the live page budget.
            data, index = ((path / name).lstat() for name in ("ctx.pages", "ctx.index"))
            if not all(stat.S_ISREG(s.st_mode) for s in (data, index)):
                raise ValueError("expected regular page and catalog files")
            report.update(generation=reader.generation, page_bytes=reader.config.page_bytes,
                          slots=reader.config.slots, record_limit=reader.config.record_limit,
                          storage_bytes=m["storage_bytes"], storage_limit=m["storage_limit"],
                          page_file_bytes=data.st_size, index_bytes=index.st_size,
                          allocated_bytes=512 * (data.st_blocks + index.st_blocks),
                          unique_pages=m["unique_pages"], references=m["references"])
            for ids, n in reader.entries():
                entry(reader.domain, ids, n, reader.export(ids) if verify else None)
    else:
        for name in inputs:
            raw = _read(name)
            rec = Record.decode(raw)
            entry(rec.domain, rec.ids, len(rec.payload), raw)
    return report


def estimate(path, page_sizes):
    """Estimate fresh CTXPG001 layouts from a single verified pass over the source."""
    sizes = sorted(set(page_sizes))
    if not sizes or any(n < 4096 or n > 1048576 or n & (n - 1) for n in sizes):
        raise ValueError("choose powers of two between 4096 and 1048576 bytes")
    pages = {size: set() for size in sizes}
    refs = dict.fromkeys(sizes, 0)
    separate = dict.fromkeys(sizes, 0)

    def count(index, record, raw):
        data = memoryview(record.payload)
        for size in sizes:
            offsets = range(0, len(data), size)
            per_key = {hashlib.sha256(data[i:i + size]).digest() for i in offsets}
            pages[size].update(per_key)
            separate[size] += len(per_key)
            refs[size] += len(offsets)

    source = scan(path, verify=True, consume=count)
    keys = source["entries"]
    # CTXPG001: fixed header, key headers and 8-byte aligned token arrays.
    fixed = 104 + sum(24 + 8 * ((e["tokens"] + 1) // 2) for e in keys)
    candidates = []
    for size in sizes:
        unique = len(pages[size])
        index = fixed + 16 * refs[size]
        candidates.append(dict(page_bytes=size, references=refs[size], unique_pages=unique,
                               cross_key_pages=separate[size] - unique,
                               repeated_pages=refs[size] - separate[size],
                               storage_bytes=size * unique, index_bytes=index,
                               total_bytes=size * unique + index, fits_index=index <= 256 << 20))
    valid = [r for r in candidates if r["fits_index"]]
    best = min(valid, key=lambda r: (r["total_bytes"], r["references"])) if valid else None
    return dict(checkpoints=len(keys), logical_bytes=source["logical_bytes"],
                page_bytes_for_min_size=best["page_bytes"] if best else None, candidates=candidates)


def _sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(work, dest):
    # Atomic no-replace even if a second migrator races with this process.
    lib = C.CDLL(None, use_errno=True)
    try:
        rename = lib.renameat2
    except AttributeError:
        raise OSError("migration needs Linux renameat2 support") from None
    rename.argtypes = [C.c_int, C.c_char_p, C.c_int, C.c_char_p, C.c_uint]
    rename.restype = C.c_int
    if rename(-100, os.fsencode(work), -100, os.fsencode(dest), 1):  # RENAME_NOREPLACE
        e = C.get_errno()
        raise OSError(e, os.strerror(e), str(dest))
    _sync(dest.parent)


def _write(path, raw):
    with path.open("xb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())

def migrate(source, dest, target, *, slots, page_bytes, record_limit, storage_bytes):
    if os.path.lexists(dest):
        raise FileExistsError(f"destination already exists: {dest}")
    if source.resolve() in dest.resolve().parents:
        raise ValueError("choose a destination outside the source directory")
    with tempfile.TemporaryDirectory(prefix=".ctx-migrate-", dir=dest.parent) as tmp:
        work = Path(tmp) / "store"
        work.mkdir(mode=0o700)
        writer = None

        def copy(index, record, raw):
            nonlocal writer
            if index >= slots or index >= 1024:
                raise ValueError("more keys than destination slots; increase --slots")
            if target == "v1":
                _write(work / f"ctx-{index:08x}", raw)
                return
            if writer is None:
                config = Config(slots, record_limit, page_bytes, 0, storage_bytes)
                writer = Cache(record.domain, work, config)
            writer.put(record.ids, record.payload)
            if writer.metrics()["evictions"]:
                raise ValueError("destination evicted a key; increase --storage-bytes")

        try:
            original = scan(source, verify=True, consume=copy)
        finally:
            if writer is not None:
                writer.close()
        result = scan(work, verify=True)
        if sorted(e["sha256"] for e in original["entries"]) != sorted(
                e["sha256"] for e in result["entries"]):
            raise ValueError("checkpoint set changed during migration")
        _sync(work)
        _publish(work, dest)
        result["destination"] = str(dest)
        return result
