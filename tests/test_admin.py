"""Drive the CLI as installed, including failures before directory publication."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from context_asm import Cache, Config


class Admin(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.v1, self.pages, self.back = [self.root / key for key in ("one", "two", "three")]
        self.v1.mkdir()
        with Cache(bytes(32), config=Config(page_bytes=4096)) as c:
            for i in range(2):
                ids = [1, 2, 3][:2+i]
                c.put(ids, b"p" * 4096 + bytes([i + 1]) * 4096)
                (self.v1 / f"ctx-{i:08x}").write_bytes(c.export(ids))

    def invoke(self, *args, ok=True):
        proc = subprocess.run(["tools/ctx", *args, "--json"], capture_output=True,
                              text=True, timeout=15)
        if not ok:
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertFalse(proc.stdout)
            return proc.stderr
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return json.loads(proc.stdout)

    def migrate(self, *args, ok=True):
        return self.invoke("migrate", self.v1, self.pages, "--to", "paged",
                           "--page-bytes", "4096", *args, ok=ok)

    def test_roundtrip_and_restart(self):
        original = self.invoke("verify", self.v1)
        new = self.migrate()
        self.assertEqual((new["references"], new["unique_pages"]), (4, 3))
        self.assertNotIn("ids", new["entries"][0])
        self.assertFalse(self.invoke("inspect", self.pages)["verified"])
        info = self.invoke("verify", self.pages, "--ids")
        self.assertEqual(sorted(e["ids"] for e in info["entries"]), [[1, 2], [1, 2, 3]])
        self.assertIn("exists", self.migrate(ok=False))
        back = self.invoke("migrate", self.pages, self.back, "--to", "v1")
        hashes = lambda result: sorted(e["sha256"] for e in result["entries"])
        self.assertEqual(hashes(original), hashes(back))
        self.assertEqual(hashes(original), hashes(self.invoke("verify", self.v1)))

    def test_estimates_match_both_real_catalogs(self):
        params = ("--page-bytes", "4096", "16384")
        plan = self.invoke("estimate", self.v1, *params)
        self.assertEqual(plan["page_bytes_for_min_size"], 4096)
        self.assertEqual(plan["candidates"][0]["cross_key_pages"], 1)
        for row, dest in zip(plan["candidates"], (self.pages, self.back)):
            result = self.invoke("migrate", self.v1, dest, "--to", "paged",
                                 "--page-bytes", str(row["page_bytes"]))
            self.assertEqual(result["storage_bytes"], row["storage_bytes"])
            self.assertEqual((dest / "ctx.index").stat().st_size, row["index_bytes"])
            replay = self.invoke("estimate", dest, *params)
            self.assertEqual(replay["candidates"], plan["candidates"])
        self.invoke("estimate", self.pages, "--page-bytes", "12345", ok=False)

    def test_retired_extents_are_not_live_pages(self):
        options = Config(slots=1, page_bytes=4096, record_limit=8192,
                         storage_bytes=4096, ram_bytes=0)
        with Cache(bytes(32), self.pages, options) as store:
            store.put([1], b"a" * 4096)
            store.put([2], b"b" * 4096)
        data = (self.pages / "ctx.pages").stat()
        index = (self.pages / "ctx.index").stat()
        for command in ("inspect", "verify"):
            info = self.invoke(command, self.pages)
            self.assertEqual(info["storage_bytes"], 4096)
            self.assertGreater(info["page_file_bytes"], info["storage_limit"])
            self.assertEqual(info["page_file_bytes"], data.st_size)
            self.assertEqual(info["index_bytes"], index.st_size)
            self.assertEqual(info["allocated_bytes"], 512 * (data.st_blocks + index.st_blocks))
        fresh = self.invoke("migrate", self.pages, self.back, "--to", "paged",
                            "--page-bytes", "4096")
        self.assertEqual(fresh["page_file_bytes"], 4096)
        self.assertEqual(fresh["entries"], info["entries"])

    def test_abort_without_partial_destination(self):
        self.migrate("--storage-bytes", "8192", ok=False)
        self.assertFalse(self.pages.exists())
        self.migrate("--slots", "1", ok=False)
        self.assertFalse(self.pages.exists())
        source = self.v1 / "ctx-00000001"
        raw = source.read_bytes()
        for data in (raw[:-1], raw[:100] + b"!" + raw[101:]):
            source.write_bytes(data)
            self.migrate(ok=False)
            self.assertFalse(self.pages.exists())
        source.unlink()
        source.symlink_to(self.v1 / "ctx-00000000")
        self.migrate(ok=False)
        self.assertEqual(list(self.root.iterdir()), [self.v1])

    def test_lock_domain_and_page_corruption(self):
        with Cache(bytes([13]) * 32) as other:
            other.put([22], b"different")
            mixed = self.v1 / "ctx-00000002"
            mixed.write_bytes(other.export([22]))
            self.migrate(ok=False)
            mixed.unlink()
        self.migrate()
        with Cache(bytes(32), self.pages, Config(page_bytes=4096)):
            self.assertIn("busy", self.invoke("verify", self.pages, ok=False))
        with (self.pages / "ctx.pages").open("r+b") as data:
            data.seek(8192)
            data.write(b"!")
        self.invoke("inspect", self.pages)
        self.invoke("verify", self.pages, ok=False)
        self.invoke("estimate", self.pages, ok=False)
        self.invoke("migrate", self.pages, self.back, "--to", "v1", ok=False)
        self.assertFalse(self.back.exists())


if __name__ == "__main__":
    unittest.main()
