"""Exercise the paired runner and read evidence without either linked store."""
import errno
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run


HERE = Path(__file__).resolve().parent
FLAGS = ["--sizes", "1", "--percent", "0", "--catalog"]
MIB = 1 << 20

# A real file round trip in separate processes. Eviction may have no effect.
WORKER = """import json, sys
from pathlib import Path

def reads():
    try:
        lines = Path('/proc/self/io').read_text().splitlines()
        return int(next(s.split()[1] for s in lines if s.startswith('read_bytes:')))
    except (OSError, StopIteration):
        return None

def phase(name, count=0):
    print(json.dumps(dict(phase=name, ns=1000, cpu_us=1, read_bytes=count, write_bytes=0)))

file = Path(sys.argv[2]) / 'payload'
data = b'x' * (1 << 20)
phase('open')
if sys.argv[6] == 'write':
    file.write_bytes(data)
    phase('full')
    print(json.dumps(dict(checkpoints=1)))
    phase('live')
else:
    start = reads()
    restored = file.read_bytes()
    end = reads()
    assert restored == data
    phase('reopen', None if None in (start, end) else end - start)
print(json.dumps(dict(verified=True, peak_kib=1024)))
"""


class ReadEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "run.jsonl"

    def report(self, trials, *options):
        return subprocess.run([sys.executable, "-B", HERE / "report.py", self.path,
                               *FLAGS, "--trials", str(trials), *options],
                              capture_output=True, text=True)

    def test_real_reopens(self):
        worker = self.root / "worker"
        worker.write_text(f"#!{sys.executable} -B\n" + WORKER)
        worker.chmod(0o700)
        subprocess.run([sys.executable, "-B", HERE / "run.py", worker, self.path,
                        "--root", self.root, *FLAGS, "--trials", "1"],
                       check=True, stdout=subprocess.DEVNULL)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        for row in rows:
            if row["run"] == "write":
                self.assertNotIn("read_evidence", row)
                continue
            count = row["stats"]["reopen"]["read_bytes"]
            expected = ("unavailable" if count is None else "zero" if count == 0 else
                        "partial" if count < MIB else "at_least_payload")
            self.assertEqual(row["read_evidence"], expected)
            if row["run"] == "advised":
                self.assertIn(row["advice"], ("requested", "unsupported"))
        summary = self.report(1)
        self.assertEqual(summary.returncode, 0, summary.stderr)
        self.assertIn("advised reopen context", summary.stdout)

    def test_unsupported_advice_does_not_hide_io_errors(self):
        (self.root / "payload").write_bytes(b"sample")
        with patch.object(os, "POSIX_FADV_DONTNEED", 4, create=True), \
                patch.object(os, "posix_fadvise", create=True) as advise:
            advise.side_effect = OSError(errno.EOPNOTSUPP, "unsupported")
            self.assertEqual(run.cold_hint(self.root), "unsupported")
            advise.side_effect = OSError(errno.EIO, "I/O error")
            with self.assertRaisesRegex(OSError, "I/O error"):
                run.cold_hint(self.root)

    def matrix(self, advised=MIB, warm=0, legacy=False):
        with self.path.open("w") as f:
            for trial in range(3):
                for store in ("context", "kvpack-plain"):
                    case = run.describe(store, 1, 0, 0, trial, False)
                    for phase in ("write", "warm", "advised"):
                        stats = {op: dict(phase=op, ns=1000, cpu_us=1, read_bytes=MIB,
                                          write_bytes=0) for op in run.phases(0, 0, phase)}
                        row = dict(case, run=phase, peak_kib=1, stats=stats,
                                   cuts=[1] if phase == "write" else [])
                        if phase == "advised" and not legacy:
                            row["advice"] = "requested"
                        if phase != "write":
                            count = 0 if phase == "warm" else MIB
                            if trial == 1 and store == "context":
                                count = warm if phase == "warm" else advised
                            stats["reopen"]["read_bytes"] = count
                        print(json.dumps(row), file=f)

    def test_legacy_report_and_exact_threshold(self):
        self.matrix(advised=MIB + 4096, legacy=True)
        summary = self.report(3)
        checked = self.report(3, "--verify-reads")
        self.assertEqual(checked.returncode, 0, checked.stderr)
        self.assertEqual(summary.stdout, checked.stdout)
        self.assertIn("at_least_payload", checked.stderr)

    def test_report_rejects_stale_evidence(self):
        self.matrix(advised=0)
        rows = [json.loads(line) for line in self.path.read_text().splitlines()]
        for row in rows:
            if row["run"] == "advised":
                row["read_evidence"] = "at_least_payload"
        self.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        checked = self.report(3, "--verify-reads")
        self.assertNotEqual(checked.returncode, 0)
        self.assertIn("inconsistent read evidence", checked.stderr)

    def test_one_bad_worker_fails_despite_median_and_open_io(self):
        for advised, warm, label in [(0, 0, "zero"), (MIB - 1, 0, "partial"),
                                    (None, 0, "unavailable"), (MIB, 4096, "partial")]:
            with self.subTest(advised=advised, warm=warm):
                self.matrix(advised, warm)
                checked = self.report(3, "--verify-reads")
                self.assertNotEqual(checked.returncode, 0)
                self.assertIn(label, checked.stderr)
                self.assertIn("1 failed", checked.stderr)
                if advised is None:
                    self.assertIn("NA", checked.stdout)


if __name__ == "__main__":
    unittest.main()
