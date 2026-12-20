"""Recheck raw parity and print paired medians; Python 3.9+, assertions enabled."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

if not __debug__:
    raise SystemExit("Assertions required")
root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "build/recorded/4090-p8/results"


def read(name):
    return (root / name).read_text()


def rows(name, lengths):
    result = []
    for r in (line.split() for line in read(name+".log").splitlines() if line.startswith("row ")):
        i = len(result)
        assert int(r[1]) == i and int(r[2]) == lengths[i], (name, i)
        pre, dec, total = map(float, r[3:6])
        ids = list(map(int, r[6:]))
        assert len(ids) == 100 and min(ids) >= 0 and 0 < pre < total and dec > 0
        result.append((pre, dec, total, ids))
    assert len(result) == len(lengths), name
    return result


def native():
    seen = {}
    logs = list(map(json.loads, read("native-final.jsonl").splitlines()))
    assert len(logs) == 27
    hits = []
    for r in logs:
        assert len(r["ids"]) == 100
        val = (r["ids"], r["sha"])
        assert seen.setdefault(r["tag"], val) == val
        if r["hit"]:
            assert r["checked"] > 0
            hits.append((r["mode"], r["hit"]))
        if r.get("device_reads"):
            print("NVMe",r["count"],r["hit"],r["checked"],r["device_reads"],
                  round(r["submit_ms"],2),round(r["promote_ms"],2))
    assert len(hits) == 10 and set(hits) == {(m,n) for m in ("ram","disk","async") for n in (1024,3584,15872)}
    for label, order in [("check","ABAABAAA"), ("warm","WABAWABAWAWA")]:
        trace = list(map(json.loads, read(label+"-final.jsonl").splitlines()))
        assert len(order) == len(trace)
        for r, tag in zip(trace, order):
            if tag != "W":
                assert r["ids"] == seen[tag][0]
    print("native: 27 x 100, 10 hits, cold and warmed A/B/A passed")
    x = json.loads(read("overlap.json"))
    assert x["pending_after_first_token"] and x["cached"] == 15872
    assert x["short_sha"] == seen["S"][1] and x["long_sha"] == seen["L"][1]
    print("concurrent read and decode:", x["observed_ready_ms"])


def paired(kv):
    groups = [512, 1115, 4075, 16075]
    canonical = {}
    for phase in ["gate","bench"]:
        lengths = groups if phase == "gate" else [512]+groups[1:]*5
        csv = read(phase+".csv").splitlines()
        assert [len(line.split(",")) for line in csv] == lengths
        if (root/"environment.txt").exists():
            assert hashlib.sha256((root/(phase+".csv")).read_bytes()).hexdigest() in read("environment.txt")
        assert json.loads(read(f"{phase}-{kv}.ok")) == dict(rows=len(lengths), matching=len(lengths)*100)
        runs = []
        for provider in ("context-q4","strata-reference"):
            name = f"{phase}-{kv}-{provider}"
            data = rows(name, lengths)
            for n, row in zip(lengths,data):
                assert canonical.setdefault(n,row[3]) == row[3], (name,n)
            runs.append(data)
            if phase == "bench":
                gpu = [int(s.split(",")[1]) for s in read(name+".gpu").splitlines()]
                print(kv,provider, "sampled max MiB", max(gpu))
                for line in read(name+".log").splitlines():
                    if line.startswith(("experts gpu=", "usage tracking:", "context.asm epochs=", "tier:")):
                        print(line)
    for i,n in enumerate(groups[1:],1):
        pair = [list(zip(*run[i::3])) for run in runs]
        desc = []
        for pre,dec,total,_ in pair:
            assert len(dec)==5
            desc.append(f"{median(pre):.3f} {median(dec):.2f} [{min(dec):.2f}–{max(dec):.2f}] {median(total):.3f}")
        print(kv,n,*desc,f"{100*(median(pair[0][1])/median(pair[1][1])-1):+.2f}%")
    return canonical


native()
for kv in ("int8", "fp16"):
    reference = paired(kv)
    if kv == "fp16":
        sizes = [512,1115,4075,16075,1115]
        for n, r in zip(sizes,rows("pressure", sizes)):
            assert reference[n] == r[3]
        text = read("pressure.log")
        a,b = map(int, re.search(r"lent=(\d+) returned=(\d+)",text).groups())
        assert a == b > 0
        print("pressure:",a,"chunks",a*int(re.search(r"granularity=(\d+)",text)[1])//1048576, "MiB")
