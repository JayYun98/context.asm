"""Exercise real CPU inference, including process boundaries and rejected state."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from record_v1 import seal
from peer import transfer

A = ("Once upon a time, a little girl named Lily lived in a house by the river. "
     "Every morning she walked down to the water with her dog and a small paper boat. "
     "The boat had a red sail and a tiny blue flag. One morning the wind blew the boat "
     "under the old wooden bridge. Lily could hear a little voice coming from the other "
     "side of the river. She looked at her dog. The dog looked at the water, then ran "
     "across the bridge. Lily followed him past the tall trees and the garden gate. "
     "There, sitting on a stone beside her boat, was a little green frog. "
     "The frog put on a hat, took a deep breath and said")
B = ("In a quiet village there was a baker who made one hundred loaves of bread every "
     "morning. On Sunday he woke up to find a family of mice in his kitchen.")
EXT = A + ", \"I have lost my way home. Can you help me?\" Lily smiled and answered"
STEPS = 64


def execute(folder, prompts, scope="owner"):
    result = subprocess.run([args.binary, args.model, str(folder), str(STEPS), scope],
                            input="\n".join(prompts) + "\n", text=True, stdout=subprocess.PIPE,
                            check=True, timeout=180)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    if len(rows) != len(prompts):
        raise AssertionError("missing response")
    return rows


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cold = dict(zip([A, B, EXT], execute("-", [A, B, EXT])))
        for row in cls.cold.values():
            if row["source"] != "off" or len(row["ids"]) != STEPS:
                raise AssertionError("bad control run")
        cls.prefix = cls.cold[A]["prompt_tokens"] - 1

    def check(self, row, prompt, source, reused):
        reference = self.cold[prompt]
        self.assertEqual(row["source"], source)
        self.assertEqual(row["reused"], reused)
        self.assertEqual(row["prompt_tokens"], reference["prompt_tokens"])
        self.assertEqual(row["prefill_tokens"], reference["prompt_tokens"] - reused)
        self.assertEqual(row["restored_bytes"] > 0, reused > 0)
        self.assertEqual(row["disk_status"], 0)
        self.assertEqual(row["ids"], reference["ids"])
        self.assertEqual(row["text"], reference["text"])

    def test_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            # One RAM slot, eight files. B evicts A from RAM.
            prompts = [A, B, A, A]
            rows = execute(directory, prompts)
            for row, prompt, tier in zip(rows, prompts, ["cold", "cold", "file", "ram"]):
                self.check(row, prompt, tier, self.prefix if tier != "cold" else 0)
            self.assertGreater(rows[0]["saved_bytes"], 0)
            self.assertEqual(rows[0]["saved_bytes"], rows[2]["restored_bytes"])
            for prompt, n in [(A, self.prefix), (EXT, self.prefix),
                              (EXT, self.cold[EXT]["prompt_tokens"] - 1), (A, self.prefix)]:
                row, = execute(directory, [prompt])
                self.check(row, prompt, "file", n)
                self.assertEqual(row["saved_bytes"] > 0, row["prefill_tokens"] > 1)
            row, = execute(directory, [A], scope="other")
            self.check(row, A, "cold", 0)
            print(f"reused {self.prefix}/{rows[0]['prompt_tokens']}, "
                  f"{rows[0]['saved_bytes']} bytes, {STEPS} greedy IDs per request")

    def test_peer(self):
        with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as dst:
            execute(src, [A])
            path, = Path(src).glob("ctx-*")
            raw = path.read_bytes()
            transfer(src, dst, raw[32:64], raw[80:80 + 4 * self.prefix])
            copied, = Path(dst).glob("ctx-*")
            self.assertEqual(copied.read_bytes(), raw)
            path.unlink()
            row, = execute(dst, [EXT])
            self.check(row, EXT, "file", self.prefix)

    def test_rejected_state(self):
        with tempfile.TemporaryDirectory() as directory:
            execute(directory, [A])
            path, = Path(directory).glob("ctx-*")
            raw = path.read_bytes()
            start = 80 + 4 * self.prefix
            broken = raw[:start] + bytes([raw[start] ^ 1]) + raw[start + 1:]
            # Corruption rejected by core; then bad engine magic inside a valid
            # envelope; finally valid sequence bytes under the wrong length key.
            shorter = bytearray(raw[:start - 4] + raw[start:])
            struct.pack_into("<QQ", shorter, 8, len(shorter), self.prefix - 1)
            for blob, source in [(broken, "cold"), (seal(broken), "rejected"),
                                 (seal(bytes(shorter)), "rejected")]:
                with self.subTest(source=source, size=len(blob)):
                    path.write_bytes(blob)
                    row, = execute(directory, [A])
                    self.check(row, A, source, 0)
                    self.assertGreater(row["saved_bytes"], 0)
                    repaired, = execute(directory, [A])
                    self.check(repaired, A, "file", self.prefix)


def measure(path):
    # Match order, warmup and generation work. Interleave independent B before
    # every file hit, then repeat A to measure RAM. Keep raw IDs for every row.
    schedule = [A] + [B, A, A] * 5
    with tempfile.TemporaryDirectory() as directory:
        off = execute("-", schedule)
        on = execute(directory, schedule)
        restart = [execute(directory, [A])[0] for _ in range(5)]
    check = Restart()
    for i, (prompt, ref, row) in enumerate(zip(schedule, off, on)):
        source = "cold" if i < 2 else ("ram" if i % 3 == 0 else "file")
        n = Restart.cold[prompt]["prompt_tokens"] - 1
        check.check(ref, prompt, "off", 0)
        check.check(row, prompt, source, n if i >= 2 else 0)
    for row in restart:
        check.check(row, A, "file", Restart.prefix)
    report = {"model_sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(),
              "steps": STEPS, "schedule": "A" + "BAA" * 5, "off": off, "on": on, "restart": restart}
    for name, group in [("off", off[2::3]), ("file", on[2::3]), ("ram", on[3::3]),
                        ("restart", restart)]:
        times = [row["ttft_us"] for row in group]
        print(name, "TTFT us", times, "median", statistics.median(times))
    Path(path).write_text(json.dumps(report, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--report")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Restart)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        sys.exit(1)
    if args.report:
        measure(args.report)
