"""A single durable handoff over a trusted, duplex byte stream (stdio or SSH)."""
from contextlib import contextmanager
import json
import math
import re
import subprocess
import threading
import time

from .sessions import Busy, Checkpoint, LIMIT, PAGE, _json, _name, digest, pages

VERSION = "CTXMOVE1"


def _message(reader):
    line = reader.readline(2 << 20)
    if not line.endswith(b"\n"):
        raise ValueError("incomplete handoff message")
    msg = json.loads(line)
    if not isinstance(msg, dict) or msg.get("protocol") != VERSION:
        raise ValueError("incompatible handoff")
    return msg


def _send(writer, **fields):
    writer.write(_json(dict(protocol=VERSION, **fields)) + b"\n")
    writer.flush()


@contextmanager
def _pause(store, name, seconds):
    if not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("invalid suspension timeout")
    epoch = None
    if store.running(name):
        if not store._marker(name, "live").exists():
            raise Busy("writer has no active generation")
        epoch = store._marker(name, "run").read_text()
        store.suspend(name)
        end = time.monotonic() + seconds
        while store.running(name):
            if time.monotonic() >= end:
                raise Busy("suspend timeout; source retained")
            time.sleep(.02)
    with store.writer(name):
        item = store.read(name)
        if store.list()[name]["snapshot"]:
            raise ValueError("branch a snapshot before migrating")
        blob = item.pack()
        if epoch and store._marker(name, "sealed").read_text() != epoch + ":" + digest(blob):
            raise ValueError("writer failed to publish its last token")
        yield blob


def receive(store, reader, writer):
    msg = _message(reader)
    name = _name(msg.get("name"))
    size, hashes = msg.get("bytes"), msg.get("pages")
    if (type(size) is not int or not 0 < size <= LIMIT or not isinstance(hashes, list)
            or len(hashes) != (size + PAGE - 1) // PAGE
            or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
        raise ValueError("invalid handoff manifest")
    with store.writer(name):
        prev = store.list().get(name)
        if prev and (prev["sha256"] != msg.get("sha") or prev["snapshot"]):
            raise ValueError("destination already exists with a different or read-only head")
        base = name if prev else msg.get("base")
        known = {}
        if base is not None:
            for page in pages(store.read(_name(base)).pack()):
                known[digest(page)] = page
        missing = {}
        for i, h in enumerate(hashes):
            if h not in known:
                missing.setdefault(h, i)
        _send(writer, need=list(missing.values()))
        for h, i in missing.items():
            n = min(PAGE, size - i * PAGE)
            data = reader.read(n)
            if len(data) != n or digest(data) != h:
                raise ValueError("short or invalid handoff page")
            known[h] = data
        blob = b"".join(known[h] for h in hashes)
        if len(blob) != size or digest(blob) != msg.get("sha"):
            raise ValueError("handoff checksum mismatch")
        if not prev:
            store._save(name, Checkpoint.unpack(blob), base=base)
            if store.read(name).pack() != blob:
                raise ValueError("published handoff failed readback")
        _send(writer, stored=msg["sha"], name=name)


def migrate(store, name, command, *, target=None, base=None, move=False, timeout=60):
    """command is a trusted receiver argv. Transfer never invokes a local shell."""
    target = _name(target or name)
    if base is not None:
        _name(base)
    with _pause(store, name, timeout) as blob:
        sha = digest(blob)
        hashes = [digest(p) for p in pages(blob)]
        transferred = 0
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as peer:
            deadline = threading.Timer(timeout, peer.kill)
            deadline.start()
            try:
                _send(peer.stdin, name=target, base=base, bytes=len(blob), sha=sha, pages=hashes)
                need = _message(peer.stdout).get("need")
                if (not isinstance(need, list) or len(need) > len(hashes)
                        or any(type(i) is not int or not 0 <= i < len(hashes) for i in need)
                        or len(set(need)) != len(need)):
                    raise ValueError("invalid handoff request")
                for i in need:
                    data = blob[i * PAGE:(i + 1) * PAGE]
                    peer.stdin.write(data)
                    transferred += len(data)
                peer.stdin.close()
                ack = _message(peer.stdout)
                if ack.get("name") != target or ack.get("stored") != sha or peer.wait(timeout=timeout):
                    raise ValueError("destination did not confirm publication")
            finally:
                deadline.cancel()
                deadline.join()
                if peer.poll() is None:
                    peer.kill()
                    peer.wait()
        if move:
            store._delete(name)
        return dict(name=target, sha256=sha, bytes=len(blob), sent_bytes=transferred,
                    pages=len(hashes), sent_pages=len(need), moved=move)
