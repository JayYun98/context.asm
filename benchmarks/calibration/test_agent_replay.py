"""Offline checks for the public trajectory projection."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import agent_replay as replay
from calibrate import session_split, workload


def history(issue):
    messages = [{"role": "system", "content": "shared instructions"},
                {"role": "user", "content": f"wrapper <pr_description>{issue}</pr_description>"}]
    for i in range(1, 7):
        messages.append({"role": "assistant", "content": f"plan\n```bash\ncmd {i}\n```"})
        messages.append({"role": "user", "content": f"<output>line\n{i}</output>"})
    return messages


class AgentReplayTest(unittest.TestCase):
    def test_requests_stop_before_each_response(self):
        trace = replay.project(history("fix\r\n issue"))
        worker, = trace["workers"]
        requests = [trace["prompts"][event["id"]] for event in worker]
        self.assertEqual(len(requests), 6)
        expected = "fix issue"
        for i, prompt in enumerate(requests, 1):
            self.assertEqual(prompt, expected)
            expected += f" $ cmd {i} > line {i}"

    def test_byte_budget_with_multibyte_text_and_empty_output(self):
        messages = history("界" * 100)
        for i in range(2, 12, 2):
            messages[i]["content"] = "```bash\n" + "a" * 100 + "\n```"
            messages[i + 1]["content"] = "<output>" + "b" * 100 + "</output>"
        last = list(replay.project(messages)["prompts"].values())[-1]
        self.assertEqual(len(last.encode()), 479)
        self.assertNotIn("\ufffd", last)
        messages[3]["content"] = "<output></output>"
        self.assertEqual(len(replay.project(messages)["prompts"]), 6)

    def test_reject_missing_turn_or_unclosed_output(self):
        messages = history("issue")
        with self.assertRaises(ValueError):
            replay.project(messages[:12])
        messages[3]["content"] = "<output>broken"
        with self.assertRaises(ValueError):
            replay.project(messages)


class PreparedReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        sources = {"train": {}, "eval": {}}
        for group, ids in replay.SOURCES.items():
            for sid in ids:
                data = json.dumps({"instance_id": sid, "messages": history(sid)}).encode()
                (self.raw / f"{sid}.traj.json").write_bytes(data)
                sources[group][sid] = hashlib.sha256(data).hexdigest()
        mock = patch.object(replay, "SOURCES", sources)
        mock.start()
        self.addCleanup(mock.stop)
        self.manifest = replay.prepare(self.root)

    def test_tampered_cache(self):
        next(self.raw.iterdir()).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            replay.prepare(self.root)

    def test_stress_is_separate_and_rejected_in_either_split(self):
        split = session_split(self.manifest)
        for group, ids in replay.SOURCES.items():
            self.assertEqual(list(split[group]), list(ids))
            manifest = json.loads(self.manifest.read_text())
            manifest[group]["stress"] = "../stress.trace"
            bad = self.manifest.with_name("bad.json")
            bad.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "require recorded"):
                session_split(bad)

    def test_stress_branches_reloads_and_displaces(self):
        spec = workload(self.root / "stress.trace")
        self.assertEqual(spec["origin"], "synthetic")
        before, after = spec["workers"]
        prompts = spec["prompts"]
        first, *others = session_split(self.manifest)["eval"].values()
        q = first["prompts"]
        self.assertEqual([e.get("cancel") for e in before], [None, "before", None, "late"])
        self.assertEqual([prompts[e["id"]] for e in before[:3]], [q["q3"], q["q4"], q["q5"]])
        edit = prompts[before[-1]["id"]]
        self.assertTrue(edit.startswith(q["q3"]))
        self.assertFalse(edit.startswith(q["q4"]))
        pressure = [s["prompts"]["q5"] for s in others]
        self.assertGreater(len(set(pressure)), 3)
        self.assertEqual([prompts[e["id"]] for e in after], [edit, *pressure, q["q5"], q["q6"]])
        self.assertTrue(all("cancel" not in e for e in after))


if __name__ == "__main__":
    unittest.main()
