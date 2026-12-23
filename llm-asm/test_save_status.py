"""Distinguish accepted RAM from a durable Qwen4 host checkpoint."""
import errno
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

EXE, MODE, PROFILE = sys.argv[1:]
REQ = 0xfedcba9876543210
PROMPT = b"abcdefgh!"


def frame(kind, req, data=b""):
    return struct.pack("<IIQ", kind, len(data), req) + data


def request(req):
    return (frame(0x1001, req, struct.pack("<If", 1, 0.) + PROMPT) +
            frame(0x1002, req) * 2)


def event(admitted, bound, error=0):
    return (f"context.asm save req={REQ:016x} cut={8:016x} admitted={admitted} "
            f"bound={bound} errno={error:016x}\n").encode()


def run(flag, directory=None, *, limited=False, twice=False):
    cmd = [EXE, flag]
    if limited:
        # Limit regular file writes only for this child. stdout/stderr are pipes.
        cmd = [sys.executable, "-B", "-c", """
import os, resource, signal, sys
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))
os.execv(sys.argv[1], sys.argv[1:])
""", *cmd]
    if directory:
        cmd = ["sh", "-c", 'exec 3<"$1"; shift; exec "$@"', "test", directory, *cmd]
    raw = request(REQ) + (request(REQ + 1) if twice else b"")
    result = subprocess.run(cmd, input=raw, capture_output=True, check=True, timeout=15)
    return result.stdout, result.stderr


def check(result, expected, *hits):
    stream, report = result
    ref, err = run("disabled", twice=len(hits) == 2)
    if err or len(ref) != 57 * len(hits):
        raise AssertionError(("bad cold stream", err, len(ref)))
    ref = bytearray(ref)
    for i, hit in enumerate(hits):
        struct.pack_into("<I", ref, 57 * i + 20, hit)
    if stream != ref or report != expected:
        raise AssertionError((stream, ref, report, expected))


enabled = "vram-failure" if PROFILE == "prefix" else "enabled"
check(run(enabled, twice=True), event(1, 0), 0, 8)
check(run("mtp"), b"", 0)
if PROFILE == "prefix":
    check(run("qsa"), b"", 0)
if MODE.startswith("paged"):
    with tempfile.TemporaryDirectory(dir="build") as folder:
        # A directory is present, but the catalog cannot be bound.
        index = Path(folder) / "ctx.index"
        index.write_bytes(b"torn")
        check(run(enabled, folder, twice=True), event(1, 0), 0, 8)
        if index.read_bytes() != b"torn":
            raise AssertionError("unexpected overwrite after a failed bind")
with tempfile.TemporaryDirectory(dir="build") as folder:
    if MODE.startswith("paged"):
        check(run(enabled, folder, limited=True), event(0, 1), 0)
    else:
        check(run(enabled, folder, limited=True, twice=True), event(1, 1, errno.EFBIG), 0, 8)
        if list(Path(folder).iterdir()):
            raise AssertionError("failed disk save left a record or temporary file")
    check(run(enabled, folder), event(1, 1), 0)
    check(run(enabled, folder), b"", 8)
print("Save status OK:", PROFILE, MODE, "no FD, write limit, recovery, restart, bypass")
