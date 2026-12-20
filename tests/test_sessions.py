"""Run against the real native store, including a crash between the two commits."""
import multiprocessing as mp
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import os
from context_asm import alignment
from context_asm.sessions import Checkpoint, Sessions, PAGE
from context_asm.migration import migrate


def state(byte):
    return Checkpoint(b"a" * PAGE + byte * PAGE + b"c" * PAGE,
                      {"kind": "slot", "profile": "a" * 64})


def crash(root):
    sessions = Sessions(root)
    sessions._publish = lambda heads: os._exit(91)
    sessions.save("work", state(b"x"), replace=True)


class Generations(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.s = Sessions(directory.name)
        self.s.save("work", state(b"b"))

    def test_atomic_publish(self):
        p = mp.get_context("spawn").Process(target=crash, args=(self.s.root,))
        p.start()
        p.join(20)
        self.assertEqual(p.exitcode, 91)
        self.assertEqual(self.s.read("work"), state(b"b"))
        self.s.save("work", state(b"y"), replace=True)
        self.assertEqual(self.s.read("work"), state(b"y"))

    def test_shared_generation(self):
        self.s.snapshot("work", "tag")
        self.s.branch("tag", "child")
        self.s.delete("work")
        with self.assertRaises(ValueError):
            self.s.save("tag", state(b"z"), replace=True)
        update = self.s.save("child", state(b"z"), replace=True)
        self.assertEqual(update["written_bytes"], PAGE)
        self.assertEqual(self.s.diff("child", "tag")["offsets"], [PAGE])
        self.s.rollback("child", "tag")
        self.s.delete("tag")
        self.assertEqual(self.s.read("child"), state(b"b"))

    def test_writer(self):
        with self.s.writer("work"):
            self.assertTrue(self.s.running("work"))
            with self.assertRaisesRegex(ValueError, "busy"):
                Sessions(self.s.root).delete("work")
            self.s.snapshot("work", "last")
        for bad in ("", "../work", ".live", "ok\nbad", "a" * 65):
            with self.assertRaises(ValueError):
                self.s.branch("last", bad)
        self.s.index.write_text(self.s.index.read_text().replace('"work"', '"renamed"'))
        with self.assertRaisesRegex(ValueError, "damaged"):
            self.s.read("renamed")


    def test_insertion_and_restart(self):
        original = Checkpoint(os.urandom(PAGE * 12), state(b"b").meta)
        self.s.save("initial", original)
        self.s.snapshot("initial", "frozen")
        data = original.state
        for count in (3, 11, 100):
            data = data[:77] + b"x" * count + data[77:7 * PAGE] + b"gap" + data[7 * PAGE:]
            item = Checkpoint(data, original.meta)
            result = self.s.save("initial", item, replace=True)
            self.assertLess(result["written_bytes"], PAGE * 5)
            self.assertEqual(Sessions(self.s.root).read("initial"), item)
        self.s.rollback("initial", "frozen")
        self.assertEqual(self.s.read("initial"), original)
        with self.assertRaisesRegex(ValueError, "map"):
            alignment.unpack(struct.pack("<I8s", 2**32 - 1, b"CTXMAP01"), PAGE)
        with self.assertRaisesRegex(ValueError, "offset"):
            alignment.unpack(bytes(PAGE * 2) + struct.pack("<III8s", 0, 7, 2, b"CTXMAP01"), PAGE)

    def test_handoff_missing_only(self):
        target = Sessions(self.s.root / "dest")
        target.save("base", state(b"z"))
        receiver = [sys.executable, "-B", Path(__file__).resolve().parents[1] / "tools/ctx",
                    "receive", "--store", target.root]
        receipt = migrate(self.s, "work", receiver, base="base")
        self.assertEqual(receipt["sent_bytes"], PAGE)
        self.assertEqual(target.read("work"), state(b"b"))
        self.assertEqual(migrate(self.s, "work", receiver, move=True)["sent_bytes"], 0)
        self.assertNotIn("work", self.s.list())

    def test_failed_move(self):
        for reply in ("wrong", "hang"):
            peer = """import sys,json,time
req = json.loads(sys.stdin.readline())
if sys.argv[1] == 'hang': time.sleep(15)
print(json.dumps(dict(protocol=req['protocol'], need=[])), flush=True)
print(json.dumps(dict(protocol=req['protocol'], name=req['name'], stored='bad')), flush=True)
"""
            with self.assertRaises(ValueError):
                migrate(self.s, "work", [sys.executable, "-c", peer, reply], move=True, timeout=1)
            self.assertEqual(self.s.read("work"), state(b"b"))


if __name__ == "__main__":
    unittest.main()
