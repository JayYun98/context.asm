"""Arithmetic fixtures only. No engine or performance evidence."""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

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
        self.train()
        self.path.write_text(self.path.read_text().replace('"trials": 5', '"trials": 1, "trials": 5'))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            c.fit(self.path, [1, 497])

    def test_holdout_excludes_training_family(self):
        spec = c.workload(Path(__file__).with_name("coding.trace"))
        self.path.write_text(json.dumps(dict(spec, origin="recorded")))
        with self.assertRaisesRegex(ValueError, "example"):
            c.workload(self.path)
        spec["prompts"]["middle"] = c.switch.PROMPT["A"] + " continued"
        self.path.write_text(json.dumps(spec))
        with self.assertRaisesRegex(ValueError, "overlap"):
            c.workload(self.path)

    def sessions(self):
        root = self.path.parent
        manifest = root / "split.json"
        manifest.write_text(json.dumps({"train": {"t": "t.trace"},
                                        "eval": {"a": "a.trace", "b": "b.trace"}}))
        for session in "tab":
            prompts = {key: f"Fixture {session} request {key}" for key in "abxmeq"}
            first = [{"id": key} for key in "aabaxmea"]
            first[2]["cancel"] = "late"
            first.insert(0, {"id": "q", "cancel": "before"})
            spec = dict(origin="recorded", prompts=prompts,
                        workers=[first, [{"id": "a"}, {"id": "x"}]])
            (root / f"{session}.trace").write_text(json.dumps(spec))
        return manifest

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", c.__file__, *args],
                              text=True, capture_output=True)

    def test_split_preflight(self):
        manifest = self.sessions()
        check = self.cli("--check-sessions", manifest)
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertEqual(json.loads(check.stdout)["eval"], ["a", "b"])
        for bad in ['{"train": {}, "eval": {"a": "a.trace"}}',
                    '{"train": {"t": "t.trace"}, "eval": {"t": "a.trace"}}',
                    '{"train": {"t": "t.trace"}, "eval": {"a": "t.trace"}}',
                    '{"train": {"t": "t.trace", "t": "a.trace"}, "eval": {"b": "b.trace"}}']:
            with self.subTest(manifest=bad):
                manifest.write_text(bad)
                self.assertEqual(self.cli("--check-sessions", manifest).returncode, 2)

    def test_split_checks_cancelled_prompts_and_origin(self):
        manifest = self.sessions()
        path = manifest.parent / "a.trace"
        spec = json.loads(path.read_text())
        example = c.workload(Path(__file__).with_name("coding.trace"))
        for bad in ("  FIXTURE T   request q ", example["prompts"]["parse"].upper() + " continued",
                    c.switch.PROMPT["A"]):
            with self.subTest(prompt=bad[:12]):
                spec["prompts"]["q"] = bad
                path.write_text(json.dumps(spec))
                self.assertEqual(self.cli("--check-sessions", manifest).returncode, 2)
        path.write_text(json.dumps(example))
        self.assertEqual(self.cli("--check-sessions", manifest).returncode, 2)

    def recorded_run(self, shift_a=-10, shift_b=50):
        manifest = self.sessions()
        results = manifest.parent / "results.jsonl"
        engine = [Path(sys.executable), Path(__file__)]
        calibration = self.train([1, 497], binary=c.digest(engine[0]), model=c.digest(engine[1]))
        args = SimpleNamespace(sessions=[manifest, results], hits=2,
                               retain=0, trials=5, run=engine)
        repeats = Counter()

        def replay(driver, model, spec, name, flags, directory):
            sid = spec["prompts"]["a"].split()[1]
            trial = repeats[sid, name]
            repeats[sid, name] += 1
            offset = {"t": 200, "a": 0, "b": 100}[sid]
            shift = (shift_a if sid == "a" else shift_b) if name == "fitted" else 0
            workers = fixture("multi" if name in ("fixed", "fitted") else name, trial + offset)
            workers[0]["wall_us"] += shift
            for w in workers:
                for row in w["rows"]:
                    n, k = row["prompt_tokens"], row["reused"]
                    row["ids"] = [1000 + offset + n] * 16
                    row["ttft_us"] += shift + (5000 if n == 38 else 0)
                    row["generation_us"] = row["ttft_us"] + row["decode_us"]
                    if name in ("fixed", "fitted"):
                        cache = row["cache"]
                        cache.update(ram_limit=64 << 20, storage_limit=384 << 20, device_limit=0,
                                     ram_bytes=cache["storage_bytes"], device_bytes=0)
                    if name == "fitted":
                        price = 40000 if row["source"] == "file" else 10000
                        restore = price * (k // 32)
                        row["plan"] = dict(tokens=k, restore=restore, cold=20000*n,
                                           total=restore+20000*(n-k))
            return workers

        with patch.object(c, "replay", replay):
            report = c.evaluate(args, calibration)
        command = [self.path, "--sessions", manifest, results, "--hits", "2", "--retain", "0"]
        return report, command

    def test_session_pairs_and_offline_recheck(self):
        report, command = self.recorded_run()
        offline = self.cli(*command)
        self.assertEqual(offline.returncode, 0, offline.stderr)
        self.assertEqual(json.loads(offline.stdout), report)
        self.assertEqual(report["baseline"], "fixed")
        comparison = report["comparison"]
        self.assertEqual(set(comparison["by_session"]), {"a", "b"})
        self.assertEqual(comparison["by_session"]["a"]["fitted"]["delta"]["generation_us"], -500)
        overall = comparison["overall"]
        self.assertEqual(overall["fixed"]["generation_us"], 176100)
        self.assertEqual(overall["fixed"]["completed"], 90)
        self.assertEqual(overall["fixed"]["p95_us"], 3110)
        self.assertEqual(overall["fitted"]["delta"],
                         dict(generation_us=2000, wall_us=200, p95_us=50))
        self.assertEqual(overall["fitted"]["paired_delta"]["p95_us"],
                         dict(min=-10, median=20, max=50))
        self.assertEqual(overall["off"]["delta"]["p95_us"], 110)
        self.assertEqual(overall["last-cut"]["delta"]["p95_us"], -50)
        self.assertFalse(comparison["promotion"]["eligible"])

    def test_promotion_requires_lower_total_and_no_pooled_p95_regression(self):
        for shifts, reasons in [((-10, 0), []), ((0, 0), ["generation_not_lower"]),
                                ((-10, 1), ["p95_regression"])]:
            with self.subTest(shifts=shifts):
                report, command = self.recorded_run(*shifts)
                command[3].unlink()
                decision = report["comparison"]["promotion"]
                self.assertEqual(decision["pairs"], 10)
                self.assertEqual(decision["eligible"], not reasons)
                self.assertEqual(decision["reasons"], reasons)
                self.assertEqual(decision["limits"]["ram_limit"], 64 << 20)
                self.assertEqual(decision["reused_tokens_delta"], 0)

    def test_promotion_checks_each_budget_after_reload_offline(self):
        _, command = self.recorded_run(shift_b=0)
        results = command[3]
        raw = [json.loads(line) for line in results.read_text().splitlines()]
        for name, key, value in [("fixed", "ram_limit", None), ("fitted", "ram_limit", 32 << 20),
                                 ("fitted", "storage_limit", 64 << 20), ("fixed", "device_limit", False),
                                 ("fitted", "ram_bytes", 65 << 20)]:
            with self.subTest(name=name, key=key):
                cache = raw[-1]["b"][name][-1]["rows"][-1]["cache"]
                old = cache.pop(key)
                if value is not None:
                    cache[key] = value
                results.write_text("".join(json.dumps(row)+"\n" for row in raw))
                offline = self.cli(*command)
                self.assertEqual(offline.returncode, 0, offline.stderr)
                decision = json.loads(offline.stdout)["comparison"]["promotion"]
                self.assertFalse(decision["eligible"])
                self.assertEqual(decision["reasons"], ["unverified_memory"])
                self.assertIsNone(decision["limits"])
                cache[key] = old

    def test_reject_mixed_or_incomplete_sessions(self):
        _, command = self.recorded_run()
        manifest, results = command[2:4]
        raw = [json.loads(line) for line in results.read_text().splitlines()]
        train, first, second = raw[1:4]
        late = train["t"][0]["rows"][2]
        for obj, key, value, error in [
                (late, "ids", first["a"]["off"][0]["rows"][2]["ids"], "matches training"),
                (first, "a", second["a"], "duplicate evaluation"),
                (first["a"]["fitted"][0]["rows"][0]["plan"], "total", 1, "unexpected plan"),
                (raw, 2, {"a": first["a"]}, "sessions"),
                (raw, 1, {}, "sessions"),
                (first, "a", {"off": first["a"]["off"]}, "unpaired")]:
            with self.subTest(error=error):
                old = obj[key]
                obj[key] = value
                results.write_text("".join(json.dumps(row)+"\n" for row in raw))
                invalid = self.cli(*command)
                self.assertEqual(invalid.returncode, 2)
                self.assertIn(error, invalid.stderr)
                obj[key] = old
        results.write_text("".join(json.dumps(row)+"\n" for row in raw))
        trace = manifest.parent / "t.trace"
        trace.write_text(trace.read_text().replace("Fixture t", "Changed t"))
        self.assertIn("provenance", self.cli(*command).stderr)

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
        self.assertNotIn("promotion", result)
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
