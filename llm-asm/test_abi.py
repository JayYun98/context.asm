"""Drive the pinned engine's BEGIN/NEXT framing with the NASM mock GPU."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe, mode = sys.argv[1:]


def frame(kind, req, data=b""):
    return struct.pack("<IIQ", kind, len(data), req) + data


def command(directory, *flags):
    if directory:
        return ["sh", "-c", 'exec 3<"$1"; shift; exec "$@"', "test", directory, exe, *flags]
    return [exe, *flags]


def check(cases, *flags, directory=None):
    requests = bytearray()
    expected = bytearray()
    for req, (prompt, cached, *temp) in enumerate(cases, 1):
        payload = struct.pack("<If", 1, temp[0] if temp else 0) + prompt
        requests += frame(0x1001, req, payload) + frame(0x1002, req)
        expected += frame(0x1101, req, struct.pack("<II", len(prompt), cached))
        expected += frame(0x1102, req, prompt[-1:])
    cmd = command(directory, *flags)
    run = subprocess.run(cmd, input=requests, stdout=subprocess.PIPE, timeout=60 if "large" in flags else 10)
    if run.returncode or run.stdout != expected:
        raise AssertionError((cmd, run.returncode, run.stdout, expected))


def session(prompt, hit=0, directory=None):
    cmd = command(directory, "enabled" if directory else "disabled", "trace")
    limit = 8
    tokens = min(limit, 32 - len(prompt) + 1)
    request = frame(0x1001, 1, struct.pack("<If", limit, 0.) + prompt)
    request += frame(0x1002, 1) * (tokens + 1)
    with tempfile.TemporaryFile(dir="build") as trace:
        result = subprocess.run(cmd, input=request, stdout=subprocess.PIPE, stderr=trace,
                                check=True, timeout=10)
        trace.seek(0)
        state_size = 16 + 2 * (32 * 16 + 1) + 24 + 8192 * 9 * 4 + 64
        before, after = trace.read(state_size), trace.read(state_size)
        if len(after) != state_size or trace.read(1):
            raise AssertionError(("incomplete or extra state", prompt))
        positions = struct.unpack_from("<Q", before)[0], struct.unpack_from("<Q", after)[0]
        if positions != (hit, len(prompt)):
            raise AssertionError(("prefill positions", prompt, hit, positions))
    ready = frame(0x1101, 1, struct.pack("<II", len(prompt), hit))
    stream = result.stdout[len(ready):]
    end = frame(0x1103, 1)
    if not result.stdout.startswith(ready) or stream[17 * tokens:] != end:
        raise AssertionError((cmd, prompt, hit, result.stdout))
    for i in range(tokens):
        piece = stream[17 * i:17 * (i + 1)]
        if piece != frame(0x1102, 1, piece[16:]):
            raise AssertionError((prompt, i, piece))
    return before, after, stream


def restart():
    a = b"abcdefgh!"
    extended = a + b"ijklmnopqrstuvwxyz123"
    cases = [(a, 0), (b"abcdWXYZ!", 0), (a, 8), (extended, 8), (extended, 28), (a, 8)]
    cold = {}
    with tempfile.TemporaryDirectory(dir="build") as folder:
        for prompt, hit in cases:
            initial, final, stream = session(prompt)
            if cold.setdefault(prompt, (final, stream)) != (final, stream):
                raise AssertionError(("inconsistent cold run", prompt))
            expected = session(prompt[:hit])[1] if hit else initial
            before, after, actual = session(prompt, hit, folder)
            if before != expected or after != final or actual != stream:
                raise AssertionError((prompt, hit, "restore", before == expected,
                                      "prefill", after == final, "continuation", actual == stream))


for flag in [(), ("fp32",)]:
    check([(b"abc", 0), (b"abcd", 0), (b"wxyz?", 0), (b"abcd!", 4),
           (b"abcd!", 0, 0.5), (b"abcd?", 4), (b"abcX?", 0),
           (b"abcdefgh!", 4), (b"abcdefgh?", 8), (b"abcdefgh", 4)], *flag)

for flag in ("disabled", "mtp", "other-model", "size-overflow", "alloc-failure"):
    check([(b"abcdefgh!", 0), (b"abcdefgh?", 0)], flag)

check([(b"abcdefgh!", 0), (b"abcdefgh?", 8)], "large")
print("ABI OK: >128 MiB, allocation failure, A/B/A, whole checkpoints, suffix, FP16/32, sampling, bypasses")
if mode in ("disk", "disk-fixture", "paged", "paged-fixture"):
    restart()
    print("Restart OK: A/B/A, extended A, original A; cold mock state, TOKEN frames and END")
    with tempfile.TemporaryDirectory(dir="build") as folder:
        check([(b"abcdefgh!", 0)], directory=folder)
        check([(b"abcdefgh?", 8)], directory=folder)
        check([(b"abcdefgh?", 0)], "chunk2", directory=folder)
        if mode.startswith("paged"):
            record = Path(folder) / "ctx.pages"
            record.write_bytes(b"")
        else:
            record, = Path(folder).glob("ctx-*")
            record.write_bytes(record.read_bytes()[:-1])
        check([(b"abcdefgh?", 0)], "chunk2", directory=folder)
    print("FD 3 OK: restart restore, changed chunk size and truncated record fallback")
