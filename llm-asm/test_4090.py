"""Replay recorded Qwen4 IDs, not inference. The traces do not contain raw pieces."""
import json
from pathlib import Path
import unittest


BENCH = Path(__file__).resolve().parents[1] / "build/recorded"
ORIGINAL = BENCH / "2026-12-15-4090"
FIXED = BENCH / "4090-p8/results"


class RecordedParity(unittest.TestCase):
    def streams(self, path, warm):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        # check.py and warmcheck.py record the mode, but not the prompt tag.
        schedule = [("off", "ABA"), ("ram", "ABA"), ("seed", "A"), ("disk", "A")]
        result = {}
        for mode, prompts in schedule:
            for tag in ("W" if warm else "") + prompts:
                row = rows.pop(0)
                hit = tag == "A" and (mode == "disk" or (mode == "ram" and (mode, tag) in result))
                self.assertEqual((row["label"], row["n"]), (mode, 55 if tag == "W" else 1115))
                self.assertEqual((row["hit"], row["device_bytes_compared"]),
                                 (1024, 87_130_112) if hit else (0, 0))
                ids = row["ids"]
                self.assertEqual(len(ids), 100)
                self.assertTrue(all(type(token) is int and token >= 0 for token in ids))
                result.setdefault((mode, tag), []).append(ids)
        self.assertFalse(rows)
        self.assertEqual(*result["ram", "A"])
        self.assertEqual(result["seed", "A"], result["disk", "A"])
        return result

    def test_restart_against_cold(self):
        for warm, old, new, first_error in [
            (False, "trace.jsonl", "check-final.jsonl", 3),
            (True, "warm.jsonl", "warm-final.jsonl", 1),
        ]:
            with self.subTest(warm=warm):
                first, last = self.streams(ORIGINAL / old, warm)["off", "A"]
                mismatch = next((i for i, (a, b) in enumerate(zip(first, last), 1) if a != b), None)
                self.assertEqual(mismatch, first_error)

                streams = self.streams(FIXED / new, warm)
                for (mode, tag), series in streams.items():
                    for ids in series:
                        self.assertEqual(ids, streams["off", tag][0], (new, mode, tag))


if __name__ == "__main__":
    unittest.main()
