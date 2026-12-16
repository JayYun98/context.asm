"""Linux x86-64, after make all. Run separately so the test owns its children."""
import ctypes as C
import errno
import os
import unittest

import test_context as core

submit = core.bind("submit", core.N, core.P, core.P, core.N)
complete = core.bind("complete", C.c_int64, core.P, core.N)


class Async(unittest.TestCase):
    pool = core.Cache.pool
    disk = core.Cache.disk

    def setUp(self):
        self.key = (4, 5, 6)
        writer, self.fd, root = self.disk()
        self.assertTrue(core.save(writer, self.key, b"checkpoint"))
        self.path, = root.iterdir()
        self.cache = self.pool(slots=1)
        self.assertTrue(core.attach(self.cache, self.fd, 8))

    def start(self):
        buf = C.create_string_buffer(core.ids(self.key + (7,)))
        self.assertEqual(submit(self.cache, buf, 4), 1)
        C.memset(buf, 0, len(buf))

    def test_completed_read_survives_unlink(self):
        c = self.cache
        self.start()
        self.assertEqual(submit(c, core.ids(self.key), 3), 0)
        event = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT)
        self.assertEqual(event.si_code, os.CLD_EXITED)
        self.path.unlink()
        self.assertEqual(complete(c, 0), 3)
        self.assertEqual(complete(c, 0), 0)
        self.assertEqual(core.read(c, self.key), (3, b"checkpoint"))
        self.assertEqual(core.tier(c), 1)
        self.assertEqual(submit(c, core.ids(self.key), 3), 0)
        with self.assertRaises(ChildProcessError):
            os.waitpid(event.si_pid, os.WNOHANG)

    def test_validation_and_retry(self):
        c = self.cache
        self.assertTrue(core.save(c, (4,), b"short"))
        data = self.path.read_bytes()
        for damaged in (data[:-1], data + b"x", data[:-1] + b"Z",
                        data[:32] + b"z"*32 + data[64:]):
            self.path.write_bytes(damaged)
            self.start()
            self.assertEqual(complete(c, 1), 0)
            self.assertEqual(core.read(c, (4,)), (1, b"short"))
        self.path.write_bytes(data)
        self.assertEqual(submit(c, core.ids((4, 5, 8)), 3), 1)
        self.assertEqual(complete(c, 1), 0)
        self.start()
        result = complete(c, 0)
        if result == -errno.EAGAIN:
            result = complete(c, 1)
        self.assertEqual(result, 3)
        self.assertEqual(core.read(c, self.key), (3, b"checkpoint"))

    def test_newer_install_wins(self):
        c = self.cache
        self.start()
        os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOWAIT)
        self.assertTrue(core.save(c, self.key, b"newer"))
        self.assertEqual(complete(c, 1), 0)
        self.assertEqual(core.read(c, self.key), (3, b"newer"))

    def test_detach_and_destroy(self):
        c = self.cache
        self.assertEqual(submit(c, None, 1), 0)
        self.assertEqual(submit(c, core.ids(self.key), 2**64-1), 0)
        self.start()
        self.assertTrue(core.attach(c, 0, 0))
        self.assertEqual(core.read(c, self.key), (0, b""))
        self.assertEqual(submit(c, core.ids(self.key), 3), 0)
        temp = core.create(1, 4096, b"a"*32)
        self.assertTrue(temp)
        try:
            self.assertTrue(core.attach(temp, self.fd, 8))
            self.assertEqual(submit(temp, core.ids(self.key), 3), 1)
        finally:
            self.assertEqual(core.destroy(temp), 0)
        with self.assertRaises(ChildProcessError):
            os.waitpid(-1, os.WNOHANG)


if __name__ == "__main__":
    unittest.main()
