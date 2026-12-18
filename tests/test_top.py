"""Run ctx top under a PTY. Check interaction and terminal restoration."""
import fcntl
import json
import os
from pathlib import Path
import pty
import select
import signal
import struct
import subprocess
import tempfile
import termios
import time
import unittest

from context_asm import Cache, Config


class Terminal(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.dir = Path(root.name)
        self.file = self.dir / "ctx.stats.json"
        self.master, self.slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, self.slave)
        self.original = termios.tcgetattr(self.slave)
        self.resize(80)

    def resize(self, cols):
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", 24, cols, 0, 0))

    def write(self, sequence, source="ram"):
        with Cache(bytes(32), config=Config(page_bytes=4096, ram_bytes=8192)) as cache:
            cache.put([2], b"a")
            cache.match([2, 3])
            stats = cache.metrics()
        out = dict(schema=1, sequence=sequence, pid=123, page_bytes=4096, source=source,
                   reused=1, prefill_tokens=1, prompt_tokens=2, ttft_us=2356, lookup_us=101,
                   prefetched=0, generation_us=5090, steps=2, decode_tps=365.76,
                   time_ms=time.time_ns() // 1000000, cache=stats)
        tmp = self.dir / "next"
        tmp.write_text(json.dumps(out))
        os.replace(tmp, self.file)

    def expect(self, text, timeout=6):
        deadline = time.monotonic() + timeout
        output = b""
        while time.monotonic() < deadline:
            if select.select([self.master], [], [], 0.05)[0]:
                output += os.read(self.master, 16384)
                if text in output:
                    return output
        self.fail((text, output))

    def start(self):
        ps = subprocess.Popen(["tools/ctx", "top", self.dir, "--interval", "0.05"],
                              stdin=self.slave, stdout=self.slave, stderr=self.slave,
                              env={**os.environ, "TERM": "xterm-256color"})
        self.addCleanup(self.stop, ps)
        return ps

    def stop(self, ps):
        if ps.poll() is None:
            ps.kill()
            ps.wait(timeout=3)

    def test_refresh_pause_resize_resume_quit(self):
        ps = self.start()
        self.expect(b"waiting for stats")
        self.write(12)
        frame = self.expect(b"#12  ram")
        self.assertIn(b"Device   off", frame)
        os.write(self.master, b" ")
        self.expect(b"paused")
        self.write(13)
        self.resize(42)
        small = self.expect(b"Pages")
        self.assertIn(b"#12  ram", small)
        self.assertNotIn(b"#13  ram", small)
        self.assertNotIn(b"#####", small)
        os.write(self.master, b" ")
        self.expect(b"#13  ram")
        os.write(self.master, b"q")
        self.expect(b"\x1b[?1049l")
        self.assertEqual(ps.wait(timeout=5), 0)
        self.assertEqual(termios.tcgetattr(self.slave), self.original)

    def test_signals_and_invalid_frame(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.write(1, "ram\x1b[2J")
            ps = self.start()
            self.assertNotIn(b"\x1b[2J", self.expect(b"unreadable stats"))
            self.write(2)
            self.expect(b"#2  ram")
            ps.send_signal(sig)
            self.expect(b"\x1b[?1049l")
            self.assertEqual(ps.wait(timeout=5), 0)
            self.assertEqual(termios.tcgetattr(self.slave), self.original)

    def test_pipe(self):
        self.write(11)
        cmd = ["tools/ctx", "top", self.dir]
        snapshot = subprocess.check_output(cmd, timeout=5)
        self.assertNotIn(b"\x1b", snapshot)
        self.assertIn(b"2.36 ms", snapshot)
        raw = subprocess.check_output([*cmd, "--json"], timeout=5)
        self.assertEqual(json.loads(raw), json.loads(self.file.read_text()))


if __name__ == "__main__":
    unittest.main()
