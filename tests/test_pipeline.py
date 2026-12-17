"""Exercise the same checkpoint through ABI, disk, TCP and a new process."""
import subprocess
from pathlib import Path
import tempfile
import unittest

from gpu_parity import run, compare
from peer import transfer
from test_context import ids


class Pipeline(unittest.TestCase):
    def test_large_checkpoint(self):
        cmd = ["llm-asm/build/disk-fixture/mock", "large"]
        a = b"abcdefgh!"
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dest:
            (n, miss, pieces), = run(cmd, [a], 3, src)
            self.assertEqual(miss, 0)
            record, = Path(src).glob("ctx-*")
            self.assertGreater(record.stat().st_size, 128 << 20)
            transfer(src, dest, bytes([0xa5]) * 32, ids(a))
            self.assertEqual(run(cmd, [a], 3, dest), [(n, 8, pieces)])

    def test_switch_and_migrate(self):
        cmd = ["llm-asm/build/disk-fixture/mock"]
        a, b = b"abcdefgh!", b"wxyzefgh?"
        domain = bytes([0xa5]) * 32
        base = run(cmd + ["disabled"], [a, b, a], 1)
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dest:
            warm = run(cmd, [a, b, a], 1, src)
            transfer(src, dest, domain, ids(a))
            subprocess.run(["sh", "-c", 'exec build/ctx-peer prefetch 3<"$1"', "test", dest],
                           input=domain+ids(a), check=True, timeout=6)
            resumed = run(cmd, [a], 1, dest)
            compare(base, warm, resumed)
            self.assertEqual(resumed[0][1], 8)


if __name__ == "__main__":
    unittest.main(defaultTest="Pipeline")
