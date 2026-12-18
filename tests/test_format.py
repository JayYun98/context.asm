import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from record_v1 import DOMAIN, KEY, LEGACY, STATE, seal
from test_context import attach, create, destroy, export, ingest, read, save, tier


class V1(unittest.TestCase):
    def test_old_file_and_new_export(self):
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, "ctx-00000000").write_bytes(LEGACY)
            fd = os.open(directory, os.O_DIRECTORY)
            self.addCleanup(os.close, fd)
            cache = create(1, len(LEGACY), DOMAIN)
            self.addCleanup(destroy, cache)
            self.assertTrue(attach(cache, fd, 1))
            self.assertEqual(read(cache, KEY + [3]), (3, STATE))
            self.assertEqual(tier(cache), 2)
            self.assertTrue(save(cache, KEY, STATE))
            self.assertEqual(read(cache, KEY, fn=export), (3, LEGACY))
            self.assertEqual(Path(directory, "ctx-00000000").read_bytes(), LEGACY)

    def test_unknown_layout(self):
        cache = create(1, 256, DOMAIN)
        self.addCleanup(destroy, cache)
        self.assertEqual(seal(LEGACY), LEGACY)
        for raw in [b"CTXASM02" + LEGACY[8:], LEGACY[:72] + b"\1" + LEGACY[73:]]:
            self.assertFalse(ingest(cache, seal(raw), len(raw)))
        self.assertEqual(read(cache, KEY), (0, b""))

    def test_shared_contract(self):
        so = "build/libcontext.so.1"
        symbols = subprocess.check_output(["nm", "-D", "--defined-only", so], text=True)
        v1 = """abi_version bind borrow borrow_exact capture complete create destroy export fetch
                flush import match prefetch put record_version schedule serve status submit tier"""
        self.assertLessEqual({"cc_" + name for name in v1.split()},
                             {line.split()[-1] for line in symbols.splitlines()})
        dynamic = subprocess.check_output(["readelf", "-d", so], text=True)
        self.assertIn("[libcontext.so.1]", dynamic)
        self.assertNotIn("(NEEDED)", dynamic)


if __name__ == "__main__":
    unittest.main()
