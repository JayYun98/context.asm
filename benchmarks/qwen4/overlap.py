"""Check that real decode continues during a cold file read; no token tracing."""
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess
import tempfile
import time
from gpu_parity import exchange, run
from native import prompt

cmd = ["./final.bin", "-m", "main.gguf", "--ple-gguf", "ple.gguf", "--gpu", os.environ["GPU"],
       "--no-mtp", "--kv-fp16", "--max-seq", "32768", "--prefill-chunk", "512",
       "--serve-abi", "--context-cache"]
refs = {r["tag"]:r["sha"] for r in map(json.loads, Path("native-final.jsonl").read_text().splitlines())}
short, long = prompt("S", 5), prompt("L", 4010)


def check(tag, pieces):
    digest = hashlib.sha256(b"".join(struct.pack("<I",len(x))+x for x in pieces)).hexdigest()
    assert len(pieces) == 100 and digest == refs[tag]
    return digest


def status(code=0x1005, payload=b""):
    reply, data = exchange(child, code, 3, payload)
    assert reply == 0x1106
    return struct.unpack("<i", data)[0]


def begin(index, text, hit):
    code, data = exchange(child, 0x1001, index, struct.pack("<If", 100, 0.)+text)
    assert code == 0x1101 and struct.unpack("<II",data)[1] == hit


def decode(index):
    pieces = []
    while len(pieces) <= 100:
        code, data = exchange(child, 0x1002, index)
        if code == 0x1103:
            return pieces
        assert code == 0x1102
        pieces.append(data)
        if index == 1 and len(pieces) == 1:
            assert status() == -11, "no overlap seen"
    raise ValueError("missing end")


with tempfile.TemporaryDirectory(dir=".") as folder:
    (count, hit, seed), = run(cmd, [long], 100, folder)
    assert (count, hit) == (16075, 0)
    check("L", seed)
    record, = Path(folder).glob("ctx-*")
    with record.open("rb") as fp:
        os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    args = ["sh", "-c", 'd=$1; shift; exec "$@" 3<"$d"', "overlap", folder, *cmd]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            begin(1, short, 0)
            start = time.monotonic()
            assert status(0x1004, long) == 1
            submitted = time.monotonic()
            s = check("S", decode(1))
            decoded = time.monotonic()
            while (ready:=status()) == -11:
                assert time.monotonic()-start < 30
                time.sleep(.001)
            assert ready == 15872
            done = time.monotonic()
            record.unlink()  # A disk fallback cannot mask a failed promotion.
            begin(2, long, ready)
            l = check("L", decode(2))
            print(json.dumps(dict(pending_after_first_token=True, submit_ms=1000*(submitted-start),
                                  decode_end_ms=1000*(decoded-start), observed_ready_ms=1000*(done-start),
                                  cached=ready, short_sha=s, long_sha=l)))
        finally:
            child.stdin.close()
            if child.wait(timeout=15):
                raise RuntimeError(child.returncode)
