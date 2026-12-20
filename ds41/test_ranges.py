"""A deterministic GGUF, a loopback-only origin and the real Maya pack and readers."""
import hashlib
import http.server
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import unittest

from range_manifest import Manifest, publish
from range_store import Store

MAYA = Path(sys.argv.pop(1))
READER = sys.argv.pop(1)
REV = "a" * 40


def text(value):
    return struct.pack("<Q", len(value)) + value.encode()


def fixture():
    metadata = text("general.architecture") + struct.pack("<I", 8) + text("deepseek41")
    metadata += text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text("x") + text("y")
    tensors = [
        ("token_embd.weight", [4, 2], 0, b"t" * 32),
        *[(f"blk.0.ffn_{part}_exps.weight", [32, 32, 4], 0,
           b"".join(bytes([10 * r + e]) * 4096 for e in range(4)))
          for r, part in enumerate(("gate", "down", "up"), 1)],
        ("blk.0.engram_embd.weight", [256, 1030], 13,
         b"".join(bytes([i % 251]) * 176 for i in range(1030))),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2) + metadata
    payload = b""
    for name, dims, typ, data in tensors:
        header += text(name) + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        header += struct.pack("<IQ", typ, len(payload))
        payload += data
    return header + bytes(-len(header) % 32) + payload


class Origin(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != f"/{REV}/tiny.gguf":
            return self.send_error(404)
        a, b = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers["Range"]).groups())
        self.server.calls.append((a, b + 1))
        data = self.server.data[a:b+1]
        fault = self.server.fault
        self.send_response(200 if fault == "status" else 206)
        self.send_header("Content-Range", f"bytes {a}-{b}/{len(self.server.data) + (fault == 'range')}")
        self.send_header("Content-Length", str(len(data) + (fault == "length")))
        self.end_headers()
        if fault == "short":
            data = data[:-1]
        if fault == "digest":
            data = bytes([data[0] ^ 1]) + data[1:]
        self.wfile.write(data)


class TestRanges(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.cache = self.root / "cache"
        self.path = self.root / "manifest.json"
        self.sums = self.root / "sums"
        data = fixture()
        (self.root / "tiny.gguf").write_bytes(data)
        self.sums.write_text(hashlib.sha256(data).hexdigest() + "  tiny.gguf\n")
        self.pin = publish(MAYA, self.root, self.sums, REV, self.path)
        self.manifest = Manifest.load(self.path, REV, self.pin)
        self.regions = self.manifest.shards[0].regions
        srv = stack.enter_context(http.server.ThreadingHTTPServer(("127.0.0.1", 0), Origin))
        srv.data, srv.calls, srv.fault = data, [], ""
        self.base = "http://127.0.0.1:%d/{revision}" % srv.server_port
        self.origin = srv
        thread = threading.Thread(target=srv.serve_forever, args=(0.05,))
        thread.start()
        stack.callback(thread.join)
        stack.callback(srv.shutdown)

    def launch(self, e=1, row=5, offline=False, failure=None):
        cmd = [sys.executable, "-B", Path(__file__).with_name("ranges.py"), "run",
               "--maya", MAYA, "--manifest", self.path, "--revision", REV, "--pin", self.pin,
               "--cache", self.cache, *(["--offline"] if offline else ["--base", self.base]),
               READER, str(e), str(row), "32"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if failure:
            self.assertEqual(p.returncode, 1, p.stderr)
            self.assertIn(failure, p.stderr)
            self.assertNotIn("verified expert", p.stdout)
        else:
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("verified expert + Engram", p.stdout)

    def test_engine_restart_repair(self):
        self.launch()
        dense, gate, down, up, eg = self.regions
        self.assertCountEqual(self.origin.calls, [(0, dense.end), (eg.start, eg.start + eg.block)] +
                              [(r.start + 4096, r.start + 8192) for r in (gate, down, up)])
        self.origin.calls.clear()
        self.launch(offline=True)
        self.launch(e=3, offline=True, failure="offline miss")
        self.launch(row=1026, offline=True, failure="offline miss")
        with (self.cache / self.pin / "tiny.gguf.part").open("r+b") as f:
            f.seek(gate.start + 4096)
            f.write(b"\xff")
        self.launch(offline=True, failure="corruption")
        self.assertFalse(self.origin.calls)
        self.launch()
        self.assertEqual(self.origin.calls, [(gate.start + 4096, gate.start + 8192)])
        self.launch(offline=True)

    def store(self, stack, ahead=0, budget=10**6):
        return Store(stack, self.cache, self.manifest, self.pin, self.base, ahead, budget)

    def test_coalesced_prefetch(self):
        _, gate, down, up, _ = self.regions
        with ExitStack() as stack:
            store = self.store(stack, ahead=2)
            with self.assertRaises(BlockingIOError):
                self.store(stack)
            with ThreadPoolExecutor(12) as pool:
                list(pool.map(lambda _: store.ensure(0, gate.start, 1), range(40)))
        self.assertEqual(store.prefetched, 8192)
        self.assertCountEqual(self.origin.calls, [(r.start, r.start + 4096) for r in (gate, down, up)])

    def test_interrupted_publish(self):
        gate = self.regions[1]
        with ExitStack() as stack:
            store = self.store(stack, ahead=1)
            store.ensure(0, gate.start, 1)
        self.assertEqual(store.prefetched, 4096)
        # Data may have landed before the corresponding receipt became durable.
        with (self.cache / self.pin / "tiny.gguf.ok").open("r+b") as f:
            f.seek(1)
            f.write(b"\0")
        self.origin.calls.clear()
        with ExitStack() as stack:
            store = self.store(stack)
            store.ensure(0, gate.start, 1)
        self.assertEqual(self.origin.calls, [(gate.start, gate.start + 4096)])

    def test_bad_http_and_budget(self):
        with ExitStack() as stack:
            store = self.store(stack, budget=4096 * 5)
            for fault in ("status", "range", "length", "short", "digest"):
                self.origin.fault = fault
                with self.assertRaises((OSError, ValueError)):
                    store.ensure(0, self.regions[1].start, 1)
            with self.assertRaisesRegex(OSError, "budget"):
                store.ensure(0, self.regions[1].start, 1)
            self.assertEqual(len(self.origin.calls), 5)
        self.origin.fault = ""
        self.launch()

    def test_identity(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            Manifest.load(self.path, "b" * 40, self.pin)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Manifest.load(self.path, REV, "b" * 64)
        self.sums.write_text("0" * 64 + "  tiny.gguf\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            publish(MAYA, self.root, self.sums, REV, self.root / "bad")

    def test_restricted_replay(self):
        directory = Path(__file__).resolve().parents[1] / "benchmarks/deepseek"
        sys.path.insert(0, str(directory))
        try:
            from prime import PIN, REV as revision, jobs
        finally:
            sys.path.pop(0)
        m = Manifest.load(directory / "1214-replay.json", revision, PIN)
        with ExitStack() as stack:
            cache = Store(stack, self.cache, m, PIN, self.base, 0, 1 << 30)
            self.assertEqual(len(list(jobs(cache, 38))), 4053)
            self.assertEqual(len(list(jobs(cache, 40))), 4281)
            i, shard = next((i, s) for i, s in enumerate(m.shards)
                            if any(r.kind == "expert" for r in s.regions))
            matrix = next(r for r in shard.regions if r.kind == "expert")
            missing = next(k for k in range(matrix.count())
                           if str(cache.offsets[i, matrix] + k) not in shard.digests)
            with self.assertRaisesRegex(ValueError, "outside pinned replay"):
                cache.ensure(i, matrix.start + missing * matrix.block, 1)
            self.assertEqual(cache.spent, 0)
            self.assertFalse(self.origin.calls)


if __name__ == "__main__":
    unittest.main(verbosity=2)
