"""Drive the pinned engine's BEGIN/NEXT framing with the NASM mock GPU."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe, mode = sys.argv[1:]


def frame(kind, req, data=b""):
    return struct.pack("<IIQ", kind, len(data), req) + data


def check(cases, *flags, directory=None):
    requests = bytearray()
    expected = bytearray()
    for req, (prompt, cached, *temp) in enumerate(cases, 1):
        payload = struct.pack("<If", 1, temp[0] if temp else 0) + prompt
        requests += frame(0x1001, req, payload) + frame(0x1002, req)
        expected += frame(0x1101, req, struct.pack("<II", len(prompt), cached))
        expected += frame(0x1102, req, prompt[-1:])
    cmd = [exe, *flags]
    if directory:
        cmd = ["sh", "-c", 'exec 3<"$1"; shift; exec "$@"', "test", directory, *cmd]
    run = subprocess.run(cmd, input=requests, stdout=subprocess.PIPE, timeout=60 if "large" in flags else 10)
    if run.returncode or run.stdout != expected:
        raise AssertionError((cmd, run.returncode, run.stdout, expected))


for flag in [(), ("fp32",)]:
    check([(b"abc", 0), (b"abcd", 0), (b"wxyz?", 0), (b"abcd!", 4),
           (b"abcd!", 0, 0.5), (b"abcd?", 4), (b"abcX?", 0),
           (b"abcdefgh!", 4), (b"abcdefgh?", 8), (b"abcdefgh", 4)], *flag)

for flag in ("disabled", "mtp", "other-model", "size-overflow", "alloc-failure"):
    check([(b"abcdefgh!", 0), (b"abcdefgh?", 0)], flag)

check([(b"abcdefgh!", 0), (b"abcdefgh?", 8)], "large")
print("ABI OK: >128 MiB, allocation failure, A/B/A, whole checkpoints, suffix, FP16/32, sampling, bypasses")
if mode in ("disk", "disk-fixture"):
    with tempfile.TemporaryDirectory(dir="build") as folder:
        check([(b"abcdefgh!", 0)], directory=folder)
        check([(b"abcdefgh?", 8)], directory=folder)
        check([(b"abcdefgh?", 0)], "chunk2", directory=folder)
        record, = Path(folder).glob("ctx-*")
        record.write_bytes(record.read_bytes()[:-1])
        check([(b"abcdefgh?", 0)], "chunk2", directory=folder)
    print("FD 3 OK: restart restore, changed chunk size and truncated record fallback")
