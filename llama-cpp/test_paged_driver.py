"""Checks that use the actual engine ABI and sequence memory."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from test_restart import A, B, EXT
from ctx_workload import EXT_B


def run(cache, prompts, *options, ok=True, steps=16):
    proc = subprocess.run([args.binary, args.model, str(cache), str(steps), "paged", *options],
                          input="\n".join(prompts) + "\n", capture_output=True,
                          text=True, timeout=240)
    if not ok:
        if proc.returncode != 1 or "ctx-llama:" not in proc.stderr:
            raise AssertionError(f"expected safe rejection: {proc.returncode} {proc.stderr}")
        return []
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    rows = list(map(json.loads, proc.stdout.splitlines()))
    if len(rows) != len(prompts):
        raise AssertionError("missing generated response")
    return rows


class Paged(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prompts = [A, B, EXT]
        cls.control = dict(zip(prompts, run("-", prompts)))
        cls.prefix = cls.control[A]["prompt_tokens"]

    def exact(self, row, prompt, source, reused):
        self.assertEqual(row["source"], source)
        self.assertEqual(row["ids"], self.control[prompt]["ids"])
        self.assertEqual(len(row["ids"]), 16)
        self.assertEqual(row["reused"], reused)
        self.assertEqual(row["prefill_tokens"], row["prompt_tokens"] - reused)
        self.assertEqual(row["disk_status"], 0)
        self.assertEqual(row["generation_us"], row["ttft_us"] + row["decode_us"])
        self.assertAlmostEqual(row["decode_tps"], 15e6 / row["decode_us"])
        stats = row["cache"]
        self.assertLessEqual(stats["ram_bytes"], stats["ram_limit"])
        self.assertLessEqual(stats["storage_bytes"], stats["storage_limit"])

    def test_paged_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            cold, warm = run(folder, [A, A], "--paged", "--stats")
            self.exact(cold, A, "cold", 0)
            self.exact(warm, A, "ram", self.prefix)
            stats = json.loads((Path(folder) / "ctx.stats.json").read_text())
            self.assertEqual(stats["cache"], warm["cache"])
            self.assertEqual(stats["sequence"], 2)
            self.assertTrue({"text", "ids"}.isdisjoint(stats))
            disk, mixed = run(folder, [A, A], "--paged", "--ram-bytes", "65536")
            self.exact(disk, A, "file", self.prefix)
            self.exact(mixed, A, "mixed", self.prefix)
            disk, again = run(folder, [A, A], "--paged", "--ram-bytes", "0")
            self.exact(disk, A, "file", self.prefix)
            self.exact(again, A, "file", self.prefix)
            run(folder, [A], ok=False)
            run(folder, [A], "--paged", "--slots", "2", ok=False)
            # The bad page is absent from RAM after a process restart.
            with (Path(folder) / "ctx.pages").open("r+b") as f:
                byte = f.read(1)[0]
                f.seek(0)
                f.write(bytes([byte ^ 1]))
            miss, repaired = run(folder, [A, A], "--paged")
            self.exact(miss, A, "cold", 0)
            self.assertGreater(miss["cache"]["rejected"], 0)
            self.exact(repaired, A, "ram", self.prefix)
            hit, = run(folder, [A], "--paged")
            self.exact(hit, A, "file", self.prefix)

    def test_overlap(self):
        with tempfile.TemporaryDirectory() as folder:
            a, = run(folder, [A], "--paged")
            ram = ((a["saved_bytes"] + 65535) // 65536) * 65536
            b, replay, ext = run(folder, [B, A, EXT], "--paged", "--lookahead",
                                 "--ram-bytes", str(ram), "--io", "worker")
            self.exact(b, B, "cold", 0)
            self.exact(replay, A, "ram", self.prefix)
            self.assertEqual(replay["prefetched"], self.prefix)
            self.assertGreater(replay["cache"]["worker_reads"], 0)
            self.exact(ext, EXT, "cold", 0)
            self.assertGreater(ext["saved_bytes"], 0)

    def test_late_extension(self):
        # B -> EXT_B diverged at ID 60 when prefill was split after token 37.
        # Compare with a single call in the same microbatch configuration.
        for boundary in ("auto", "chunk32"):
            flags = ["--boundary", boundary]
            ref, = run("-", [EXT_B], *flags, steps=64)
            self.assertEqual(len(ref["ids"]), 64)
            for mode in ([], ["--paged"]):
                with self.subTest(boundary=boundary, mode=mode), tempfile.TemporaryDirectory() as path:
                    base, extension, repeat = run(path, [B, EXT_B, EXT_B], *flags, *mode, steps=64)
                    restart, = run(path, [EXT_B], *flags, *mode, steps=64)
                    for row in (extension, repeat, restart):
                        self.assertEqual(row["ids"], ref["ids"])
                    self.assertEqual(extension["reused"], 0 if boundary == "auto" else base["target"])
                    self.assertGreater(base["target"], 0)
                    self.assertEqual(repeat["source"], "ram")
                    self.assertEqual(restart["source"], "file")
                    self.assertEqual(restart["reused"], ref["target"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    args = parser.parse_args()
    unittest.main(argv=["test_paged_driver.py"])
