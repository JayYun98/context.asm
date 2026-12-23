"""Arithmetic fixtures only. No engine or performance evidence."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import calibrate as c


def fixture(name, trial):
    workers = []
    for start, end in [(0, 8), (8, 10)]:
        rows = []
        counters = dict.fromkeys(c.COUNTERS, 0)
        for i in range(start, end):
            n = [142, 142, 38, 142, 161, 142, 143, 142, 142, 161][i]
            k = c.switch.EXPECTED[name][i]
            target = n // 32 * 32
            src = "off" if name == "off" else "cold"
            if k:
                src = "file" if name == "file" or i == 8 or (i == 9 and name != "one-slot") else "ram"
            restored = k // 32
            cuts = [target] if name != "off" and k < target else []
            if name in ("multi", "file") and i in (0, 6):
                cuts.insert(0, 32)
            written = sum(cuts) // 32
            lookup = restored * (10 if src == "ram" else 40)
            capture = written * 50
            ttft = lookup + capture + 20 * (n - k)
            row = dict(prompt_tokens=n, prefill_tokens=n-k, reused=k, target=target,
                       source=src, boundary="chunk32", disk_status=0, steps=16, ids=[n] * 16,
                       restored_bytes=restored * c.PAGE, saved_bytes=written * c.PAGE,
                       lookup_us=lookup, capture_us=capture, ttft_us=ttft, decode_us=10+trial,
                       generation_us=ttft+10+trial, prefetched=0, wait_us=0, submit_us=0)
            if name != "off":
                counters["captures"] += len(cuts)
                counters["evictions"] += int(name == "one-slot" and bool(cuts) and i != 0)
                counters["read_bytes"] += row["restored_bytes"] if src == "file" else 0
                counters["written_bytes"] += row["saved_bytes"]
                counters["reused_tokens"] += k
                counters["ram_hits"] += int(src == "ram")
                counters["file_hits"] += int(src == "file")
                row["cache"] = dict(counters, shared_pages=0, rejected=0,
                                    unique_pages=written, storage_bytes=written * c.PAGE)
            if name in ("multi", "file"):
                restore = restored * (3 if src == "file" else 1)
                row.update(plan=dict(cold=1000*n, restore=restore, tokens=k,
                                     total=restore+1000*(n-k)), saved_at=cuts,
                           publications=len(cuts), skipped_at=[])
            rows.append(row)
        workers.append(dict(rows=rows, wall_us=50000))
    return workers


class Calibration(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "fixture.jsonl"

    def train(self, window=(1, 497), **overrides):
        meta = dict(binary="a"*64, model="b"*64, trials=5)
        meta.update(overrides)
        data = [meta] + [{name: fixture(name, i) for name in c.TRAIN} for i in range(5)]
        self.path.write_text("".join(json.dumps(t)+"\n" for t in data))
        return c.fit(self.path, window)

    def test_identify_prices_including_publication(self):
        self.assertEqual(self.train()["costs_ns"],
                         dict(ram=10000, file=40000, token=20000, write=50000))
        with self.assertRaisesRegex(ValueError, "insufficient"):
            self.train((38, 38))
        with self.assertRaises(ValueError):
            self.train(synthetic=True)

    def test_holdout_excludes_training_family(self):
        spec = c.workload(Path(__file__).with_name("coding.trace"))
        self.path.write_text(json.dumps(dict(spec, origin="recorded")))
        with self.assertRaisesRegex(ValueError, "example"):
            c.workload(self.path)
        spec["prompts"]["middle"] = c.switch.PROMPT["A"] + " continued"
        self.path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "overlap"):
            c.workload(self.path)

    def test_cancelled_work_restart_and_paired_outcomes(self):
        first = [{"id": key} for key in "aabaxmea"]
        first[2]["cancel"] = "late"
        first.insert(0, {"id": "unused", "cancel": "before"})
        spec = dict(origin="example", workers=[first, [{"id": "a"}, {"id": "x"}]])
        trials = []
        for i in range(5):
            trial = {name: fixture(name, i) for name in ("off", "last-cut")}
            trial["fixed"] = fixture("multi", i)
            trial["fitted"] = deepcopy(trial["fixed"])
            trials.append(trial)
        calibration = dict(costs_ns=c.STATIC, window=[1, 497], training_controls=[])
        flags = c.profiles(c.STATIC | {"write": 2}, 1, 0)
        result = c.report(spec, trials, flags, calibration)
        fitted = result["metrics"]["fitted"]
        self.assertEqual(fitted["completed"], 45)
        self.assertEqual(fitted["p95_us"], 3110)
        self.assertEqual(fitted["median_per_trial"]["wasted_us"], 822)
        self.assertEqual(fitted["median_per_trial"]["publications"], 7)
        self.assertEqual(fitted["median_per_trial"]["read_bytes"], 9*c.PAGE)
        self.assertEqual(result["paired_generation_delta_us"]["median"], 0)
        with self.assertRaisesRegex(ValueError, "matches training"):
            c.report(spec, trials, flags, dict(calibration, training_controls=self.train()["training_controls"]))
        workers = trials[-1]["fitted"]
        last = workers[-1]["rows"][-1]
        for obj, key, bad in [(last, "ids", [0]*16), (last["plan"], "total", 5),
                              (last["cache"], "written_bytes", 1), (workers[-1], "wall_us", 1)]:
            with self.subTest(key=key):
                old = obj[key]
                obj[key] = bad
                with self.assertRaises(ValueError):
                    c.report(spec, trials, flags, calibration)
                obj[key] = old


if __name__ == "__main__":
    unittest.main()
