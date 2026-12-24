"""Run the prefix profile's ABI loop, VRAM controller and host cache together."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

exe, mode, slots = sys.argv[1:]
a, b = b"abcdefgh!", b"QRSTUVWX?"
aba_hit = 8 if int(slots) >= 2 else 0


def frame(kind, req, payload=b""):
    return struct.pack("<IIQ", kind, len(payload), req) + payload


def snapshots(folder):
    return {p.name: p.read_bytes() for p in Path(folder).iterdir()}


def check(cases, flag="enabled", directory=None):
    requests = bytearray()
    offsets = []
    size = 0
    for req, (prompt, hit, *options) in enumerate(cases, 1):
        temp = options[0] if options else 0.
        count = options[1] if len(options) > 1 else 3
        payload = struct.pack("<If", count, temp) + prompt
        requests += frame(0x1001, req, payload) + frame(0x1002, req) * (count + 1)
        offsets.append((size, len(prompt), hit))
        size += 24 + count * 17 + 16
    cold = subprocess.run([exe, "disabled"], input=requests, stdout=subprocess.PIPE,
                          check=True, timeout=15)
    expected = bytearray(cold.stdout)
    if len(expected) != size:
        raise AssertionError(("cold size", len(expected), size))
    for req, (offset, length, hit) in enumerate(offsets, 1):
        ready = frame(0x1101, req, struct.pack("<II", length, 0))
        if expected[offset:offset+24] != ready:
            raise AssertionError(("cold READY", req))
        struct.pack_into("<I", expected, offset+20, hit)
    cmd = [exe, flag]
    if directory:
        cmd = ["sh", "-c", 'exec 3<"$1"; shift; exec "$@"', "test", directory, *cmd]
    result = subprocess.run(cmd, input=requests, stdout=subprocess.PIPE, timeout=15)
    if result.returncode or result.stdout != expected:
        first = next((i for i, (x, y) in enumerate(zip(result.stdout, expected)) if x != y),
                     min(len(result.stdout), len(expected)))
        raise AssertionError((cmd, result.returncode, first, result.stdout[first:first+8],
                              expected[first:first+8]))


for flag in ("enabled", "fp32"):
    check([(a, 0), (b, 0), (a, aba_hit), (a, 9), (a[:-1] + b"?", 8)], flag)
    check([(a, 0), (a[:4], 0), (a, 4), (a, 9), (b"abcdefgh?", 4), (b, 0), (b"QRSTZ", 0)], flag)
    check([(b, 0), (a[:4], 0), (a, 4), (b, aba_hit), (b"QRSTZ", 0)], flag)
    check([(a, 0), (a, 0, 0.5), (a, 8), (b, 0, 0.5), (a, 8)], flag)
    check([(b, 0, 0.5), (b, 0)], flag)
    check([(a, 0, 0., 0), (a, 9), (a, 0, 0.5, 0), (a, 8)], flag)

for flag in ("mtp", "no-mtp-omitted", "other", "alloc-failure", "size-overflow"):
    check([(a, 0), (b, 0), (a, 0), (a, 0)], flag)
check([(a, 0), (a, 8)], "vram-failure")
check([(a, 0), (a, 8), (b, 0), (a, aba_hit)], "Host")
check([(a, 0), (a, 9), (b, 0), (a, 0)], "VRAM")
if mode.startswith(("disk", "paged")):
    with tempfile.TemporaryDirectory(dir="build") as folder:
        check([(a, 0), (a, 9)], "VRAM", folder)
        if list(Path(folder).iterdir()):
            raise AssertionError("VRAM-only wrote host checkpoints")
        check([(a, 0), (a, 8)], "Host", folder)
        check([(a, 0)], "VRAM", folder)
        check([(a, 8)], "Host", folder)
long = b"x" * 2052
check([(a, 0), (a, 0), (long, 0), (long, 0)], "qsa")
if "-qsa" in Path(exe).parent.name:
    check([(a, 0), (a, 0)], "Unaligned")
    check([(a, 0), (a, 0, 0.5), (a, 8)], "Indexed")
    check([(a, 0), (a, 0)], "MtpIndexed")
    for n in (2051, 2052, 2053, 2561):
        prompt = b"x" * n
        cut = (n - 1) // 4 * 4
        check([(prompt, 0), (b, 0), (prompt, cut if aba_hit else 0), (prompt, n)], "Indexed")
        if mode.startswith(("disk", "paged")):
            with tempfile.TemporaryDirectory(dir="build") as folder:
                check([(prompt, 0)], "Indexed", folder)
                saved = snapshots(folder)
                check([(prompt, 0, 0.5)], "Indexed", folder)
                check([(prompt, 0), (prompt, 0)], "MtpIndexed", folder)
                if not saved or snapshots(folder) != saved:
                    raise AssertionError("indexed bypass changed checkpoints")
                check([(prompt, cut)], "Indexed", folder)
                check([(prompt, 0)], "Host", folder)
print("Prefix ABI OK: cold, A/B/A, VRAM leaf and parent, invalidation, FP16/32, sampling, MTP, QSA")

if mode.startswith("disk"):
    with tempfile.TemporaryDirectory(dir="build") as folder:
        check([(a, 0), (b, 0)], directory=folder)
        check([(a, 8), (a, 9)], directory=folder)
        for flag in ("chunk2", "kq-off", "fp32"):
            check([(a, 0)], flag, folder)
            check([(a, 0)], directory=folder)
        for flag in ("qsa", "mtp", "no-mtp-omitted"):
            check([(a, 0), (a, 0)], flag, folder)
        check([(a, 8)], directory=folder)
        for record in Path(folder).glob("ctx-*"):
            data = record.read_bytes()
            if mode == "disk" and data[32:64] == Path("context.domain").read_bytes():
                raise AssertionError("prefix record uses the legacy domain")
            record.write_bytes(data[:-1])
        check([(a, 0)], directory=folder)
    print("Prefix disk OK: restart, incompatible runtime profiles, truncated records")
