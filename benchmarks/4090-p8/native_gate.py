"""Strict token piece and token ID parity. Run on the trace-only binary."""
from pathlib import Path
import hashlib
import json
import os
import struct
import subprocess as sp
import tempfile
import time
from gpu_parity import exchange
from native import prompt

cmd = ["./q4trace", "-m", "main.gguf", "--ple-gguf", "ple.gguf", "--gpu", os.environ["GPU"],
       "--no-mtp", "--kv-fp16", "--max-seq", "32768", "--prefill-chunk", "512", "--serve-abi"]


def io():
    return {s[0]:int(s[1].split("=")[1]) for line in Path("/sys/fs/cgroup/io.stat").read_text().splitlines()
            if (s:=line.split()) and s[1].startswith("rbytes=")}


def series(mode, folder, runs):
    args = cmd + (["--context-cache"] if mode != "off" else [])
    if folder:
        args = ["sh", "-c", 'd=$1; shift; exec "$@" 3<"$d"', "gate", folder, *args]
    with tempfile.TemporaryFile() as trace:
        child = sp.Popen(args, stdin=sp.PIPE, stdout=sp.PIPE, stderr=trace)
        try:
            seq = 0
            def send(op, data=b""):
                return exchange(child, op, seq, data)
            def status(op, data=b""):
                kind, payload = send(op, data)
                assert kind == 0x1106
                return struct.unpack("<i", payload)[0]

            for tag, n, expected in runs:
                seq += 1
                p = prompt(tag, n)
                stats = {}
                if mode == "async" and expected:
                    for f in Path(folder).glob("ctx-*"):
                        with f.open("rb") as fp:
                            os.posix_fadvise(fp.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    before = io()
                    start = time.monotonic()
                    assert status(0x1004,p) == 1
                    stats["submit_ms"] = (time.monotonic()-start)*1000
                    while (ready:=status(0x1005)) == -11:
                        assert time.monotonic()-start < 30
                        time.sleep(0.001)
                    assert ready == expected, (tag,ready,expected)
                    stats["promote_ms"] = (time.monotonic()-start)*1000
                    stats["device_reads"] = {k:v-before.get(k,0) for k,v in io().items()}
                cap = 100
                kind, data = send(0x1001, struct.pack("<If", cap, 0.) + p)
                assert kind == 0x1101
                count, hit = struct.unpack("<II", data)
                assert hit == expected, (mode, tag, count, hit, expected)
                pieces = []
                for i in range(cap + 1):
                    kind, piece = send(0x1002)
                    if kind == 0x1103:
                        break
                    assert kind == 0x1102
                    pieces.append(piece)
                assert len(pieces) == cap, (tag,len(pieces))
                data = os.pread(trace.fileno(), 4*(cap+bool(hit)), trace.tell()-4*(cap+bool(hit)))
                words = list(struct.unpack("<%di"%(len(data)//4),data))
                checked = -words.pop(0) if hit else 0
                assert (checked>0) == bool(hit) and min(words)>=0
                sha = hashlib.sha256(b"".join(struct.pack("<I",len(x))+x for x in pieces)).hexdigest()
                print(json.dumps(dict(mode=mode, tag=tag, count=count, hit=hit, checked=checked,
                                      ids=words, sha=sha, **stats)), flush=True)
                if tag in baseline:
                    assert baseline[tag] == (pieces,words), ("parity",mode,tag)
                else:
                    baseline[tag] = (pieces,words)
        finally:
            child.stdin.close()
            if child.wait(timeout=30):
                raise RuntimeError(os.pread(trace.fileno(),100,0))


baseline = {}
a = ("A",270,0)
b = ("B",270,0)
lengths = [("A",270,1024),("F",1010,3584),("L",4010,15872)]
cold = [(k,n,0) for k,n,h in lengths]
series("off", None, [a,b,a]+cold+cold)
series("ram", None, [a,b]+[x for k,n,h in lengths for x in [(k,n,1024 if k=="A" else 0),(k,n,h)]])
with tempfile.TemporaryDirectory(dir=".") as folder:
    series("seed",folder,cold)
    series("disk",folder,lengths)
    series("async",folder,[("S",5,0)]+lengths)
