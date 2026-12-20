"""Invalid evidence must never become a passing replay."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "bindings/python")]
from ctx_cert import verify


class Acceptance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = json.loads((ROOT / "build/recorded/p21-p28/receipts/stories.json").read_text())
        verify(cls.original)

    def rejected(self, change, reason):
        doc = copy.deepcopy(self.original)
        change(doc["runs"])
        with self.assertRaisesRegex(ValueError, reason):
            verify(doc)

    def test_tail_and_truncation(self):
        self.rejected(lambda r: r["restart"][0]["ids"].__setitem__(-1, 0), "generated ID 64")
        self.rejected(lambda r: r["paged"][2]["ids"].pop(), "bad ID stream")
        self.rejected(lambda r: r["paged"].pop(), "incomplete run")
        self.rejected(lambda r: r["off"][2]["ids"].__setitem__(0, 1), "generated ID 1")

    def test_state_and_speed(self):
        self.rejected(lambda r: r["restart"][0].update(source="cold"), "expected file")
        self.rejected(lambda r: r["mixed"][1].update(reused=0), "incorrect prompt boundary")
        self.rejected(lambda r: r["paged"][0].update(saved_bytes=0), "checkpoint write")
        self.rejected(lambda r: r["paged"][1].update(disk_status=-5), "disk_status")
        self.rejected(lambda r: r["paged"][2].update(decode_tps=1000), "decode denominator")
        self.rejected(lambda r: r["off"][1].update(boundary="chunk32"), "wrong target")
        self.rejected(lambda r: r["prefetch"][1].update(prefetched=0), "prefetch")
        self.rejected(lambda r: r["peer"][0]["cache"].update(storage_limit=0), "storage overflow")
        self.rejected(lambda r: r["repair"][0]["cache"].update(rejected=0), "bad page")

    def test_receipt_consistency(self):
        self.rejected(lambda r: r["peer"][0].update(restored_bytes=1), "payload changed")
        self.rejected(lambda r: r["paged"][1].update(saved_bytes=9), "checkpoint size")
        self.rejected(lambda r: r["mixed"][1]["cache"].update(mixed_hits=0), "mixed_hits")
        self.rejected(lambda r: r["file_only"][0]["cache"].update(ram_bytes=1), "ram overflow")
        self.rejected(lambda r: r["file_only"][0]["cache"].update(ram_limit=4096), "retained RAM")
        self.rejected(lambda r: r["paged"][2]["cache"].update(reused_tokens=999), "reused_tokens")
        self.rejected(lambda r: r["after_repair"][0]["cache"].update(rejected=1), "bad page")
        self.rejected(lambda r: r["v1"][0].update(capture_us=10**12), "full request")


if __name__ == "__main__":
    unittest.main()
