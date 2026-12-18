"""Cross the paged/v1 boundary in fresh executions of the real ABI loop."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from context_asm import Cache
from gpu_parity import run


class Q4Formats(unittest.TestCase):
    def test_migrate_while_offline(self):
        paged = ["llm-asm/build/paged-fixture/mock"]
        legacy = ["llm-asm/build/disk-fixture/mock"]
        a = b"abcdefgh!"
        cold, = run(paged + ["disabled"], [a], 8)
        self.assertEqual((cold[0], cold[1], len(cold[2])), (9, 0, 8))
        expected = [(9, 8, cold[2])]
        with tempfile.TemporaryDirectory() as root:
            old, current, converted = [Path(root) / n for n in ("v1", "paged", "converted")]
            current.mkdir()
            self.assertEqual(run(paged, [a], 8, current), [cold])
            with Cache.inspect(current) as reader:
                options = reader.config
                self.assertEqual(reader.domain, bytes([0xa5]) * 32)
            subprocess.run(["tools/ctx", "migrate", current, old, "--to", "v1", "--json"],
                           check=True, stdout=subprocess.PIPE)
            self.assertEqual(run(legacy, [a], 8, old), expected)
            subprocess.run(["tools/ctx", "migrate", old, converted, "--to", "paged", "--json",
                            "--record-limit", str(options.record_limit),
                            "--storage-bytes", str(options.storage_bytes)],
                           check=True, stdout=subprocess.PIPE)
            self.assertEqual(run(paged, [a], 8, converted), expected)


if __name__ == "__main__":
    unittest.main()
