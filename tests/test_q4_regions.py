"""Compare pinned controller captures across fresh processes and build modes."""
import errno
import struct
import subprocess
import tempfile
import unittest

from context_asm import Cache
from gpu_parity import run

FULL = "llm-asm/build/paged-fixture/mock"
PROBE = "llm-asm/build/regions-fixture/probe"


def frame(kind, payload=b""):
    return struct.pack("<IIQ", kind, len(payload), 1) + payload


class RegionFixture(unittest.TestCase):
    full = FULL
    probe = PROBE

    def extend(self, store, prompt, mode, cached, report=None):
        cold, = run([self.full, mode], [prompt], 8)
        self.assertEqual(cold[:2], (len(prompt), 0))
        req = frame(0x1001, struct.pack("<If", 8, 0.) + prompt) + frame(0x1002) * 9
        ready = frame(0x1101, struct.pack("<II", len(prompt), cached))
        stream = b"".join(frame(0x1102, piece) for piece in cold[2]) + frame(0x1103)
        result = subprocess.run(["sh", "-c", 'exec "$2" "$3" 3<"$1"', "test", store, self.probe, mode],
                                input=req, capture_output=True, check=True, timeout=10)
        self.assertEqual(result.stdout, ready + stream)
        self.assertEqual(result.stderr, b"" if report is None else struct.pack("<4q", *report))
        return cold[2]


class Q4Regions(RegionFixture):
    def test_reopen(self):
        for mode in ("enabled", "fp32"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory(dir="build") as store, \
                    tempfile.TemporaryDirectory(dir="build") as reference:
                prompt = b"abcdefghijkl?"
                run([FULL, mode], [prompt[:4]], 8, store)
                stride = 16 if mode == "fp32" else 8
                pieces = self.extend(store, prompt, mode, 4, (0, 6, 2, 8 * 2 * stride))
                run([FULL, mode], [prompt], 8, reference)
                with Cache.inspect(store) as db, Cache.inspect(reference) as full:
                    self.assertEqual(db.match(prompt[:12], exact=True).payload,
                                     full.match(prompt[:12], exact=True).payload)
                self.assertEqual(run([FULL, mode], [prompt], 8, store), [(13, 12, pieces)])
                self.extend(store, b"abcd?", mode, 4)
                self.extend(store, b"abcXefgh?", mode, 0)

    def test_rejected_profile(self):
        with tempfile.TemporaryDirectory(dir="build") as store:
            run([FULL], [b"abcd"], 8, store)
            self.extend(store, b"abcdefgh?", "chunk2", 0)
            self.extend(store, b"abcdefgh?", "chunk2", 8)

    def test_failed_capture(self):
        with tempfile.TemporaryDirectory(dir="build") as store:
            run([FULL], [b"!bcd"], 8, store)
            self.extend(store, b"!bcdefgh?", "enabled", 4, (-errno.EINVAL, 6, 2, 4 * 2 * 8))
            with Cache.inspect(store) as db:
                self.assertIsNone(db.match(b"!bcdefgh", exact=True))
            self.extend(store, b"!bcd?", "enabled", 4)


if __name__ == "__main__":
    unittest.main()
