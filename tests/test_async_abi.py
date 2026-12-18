"""Run from the root after applying async.patch and building both mocks."""
from contextlib import contextmanager
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import unittest

from gpu_parity import exchange, run


PAGED = os.environ.get("Q4_PAGED") == "1"
DISK = "llm-asm/build/" + ("paged" if PAGED else "disk") + "-fixture/mock"
RAM = "llm-asm/build/ram/mock"
A = b"abcdefgh!"
B = b"xyz"


@contextmanager
def engine(folder, *args, exe=DISK):
    cmd = ["sh", "-c", 'exec 3<"$1"; shift; exec "$@"', "test", folder, exe, *args]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            yield child
        finally:
            child.stdin.close()
            if child.wait(timeout=15):
                raise RuntimeError(("mock failed", child.returncode))


class Prefetch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def status(self, child, prompt=None):
        result, data = exchange(child, 0x1005 if prompt is None else 0x1004, 23, prompt or b"")
        self.assertEqual(result, 0x1106)
        return struct.unpack("<i", data)[0]

    def poll(self, child):
        end = time.monotonic() + 15
        while True:
            result = self.status(child)
            if result != -11:
                return result
            self.assertLess(time.monotonic(), end)
            time.sleep(.001)

    def begin(self, child, prompt, cached):
        header = struct.pack("<If", 3, 0.)
        self.assertEqual(exchange(child, 0x1001, 7, header + prompt),
                         (0x1101, struct.pack("<II", len(prompt), cached)))

    def finish(self, child, pieces):
        for piece in pieces:
            self.assertEqual(exchange(child, 0x1002, 7), (0x1102, piece))
        self.assertEqual(exchange(child, 0x1002, 7), (0x1103, b""))

    def test_interleaved_decode_and_large_restore(self):
        cold = run([RAM, "disabled"], [A, B], 3)
        self.assertEqual(run([DISK, "large"], [A], 3, self.root), cold[:1])
        if PAGED:
            from context_asm import Cache
            with Cache.inspect(self.root) as reader:
                self.assertGreater(reader.metrics()["logical_bytes"], 128 << 20)
                self.assertGreater(reader.metrics()["shared_pages"], 0)
            record = self.root / "ctx.pages"
        else:
            record, = self.root.glob("ctx-*")
            self.assertGreater(record.stat().st_size, 128 << 20)
        with engine(self.root, "large") as child:
            self.begin(child, B, 0)
            self.assertEqual(exchange(child, 0x1002, 7), (0x1102, cold[1][2][0]))
            self.assertEqual(self.status(child, A), 1)
            self.assertEqual(self.status(child, A), 0)
            self.finish(child, cold[1][2][1:])
            self.assertEqual(self.poll(child), 8)
            if PAGED:
                record.write_bytes(b"")  # even an already open fd can no longer read it
            else:
                record.unlink()
            self.begin(child, A, 8)
            self.finish(child, cold[0][2])

    def test_begin_joins_and_rechecks_tokens(self):
        cold = run([DISK], [A], 3, self.root)
        with engine(self.root) as child:
            self.assertEqual(self.status(child, A), 1)
            self.begin(child, A, 8)
            self.finish(child, cold[0][2])
            self.assertEqual(self.status(child), 0)
        with engine(self.root) as child:
            self.assertEqual(self.status(child, A), 1)
            self.begin(child, b"abcdZZZZ!", 0)
            self.finish(child, cold[0][2])

    def test_bad_record_and_disabled(self):
        cold = run([DISK], [A], 3, self.root)
        if PAGED:
            record = self.root / "ctx.pages"
        else:
            record, = self.root.glob("ctx-*")
        record.write_bytes(record.read_bytes()[:-1])
        with engine(self.root) as child:
            for invalid in (b"", b"x"*4, b"x"*33):
                self.assertEqual(self.status(child, invalid), 0)
            self.assertEqual(self.status(child, A), 1)
            self.assertEqual(self.poll(child), 0)
            self.begin(child, A, 0)
            self.finish(child, cold[0][2])
        for exe, flags in [(RAM, []), (DISK, ["disabled"])]:
            with engine(self.root, *flags, exe=exe) as child:
                self.assertEqual(self.status(child, A), 0)
                self.assertEqual(self.status(child), 0)


if __name__ == "__main__":
    unittest.main()
