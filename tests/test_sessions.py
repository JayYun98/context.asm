"""Run against the real native store, including a crash between the two commits."""
import multiprocessing as mp
import tempfile
import unittest
import os
from context_asm.sessions import Checkpoint, Sessions, PAGE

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


if __name__ == "__main__":
    unittest.main()
