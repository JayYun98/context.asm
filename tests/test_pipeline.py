"""Exercise the same checkpoint through ABI, disk, TCP and a new process."""
import subprocess
import tempfile
import unittest

from gpu_parity import run, compare
from test_context import Cache, ids


class Pipeline(unittest.TestCase):
    bridge = Cache.bridge

    def test_switch_and_migrate(self):
        cmd = ["llm-asm/build/disk-fixture/mock"]
        a, b = b"abcdefgh!", b"wxyzefgh?"
        domain = bytes([0xa5]) * 32
        base = run(cmd + ["disabled"], [a, b, a], 1)
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dest:
            warm = run(cmd, [a, b, a], 1, src)
            self.bridge(src, dest, domain, a)
            subprocess.run(["sh", "-c", 'exec build/ctx-peer prefetch 3<"$1"', "test", dest],
                           input=domain+ids(a), check=True, timeout=6)
            resumed = run(cmd, [a], 1, dest)
            compare(base, warm, resumed)
            self.assertEqual(resumed[0][1], 8)


if __name__ == "__main__":
    unittest.main(defaultTest="Pipeline")
