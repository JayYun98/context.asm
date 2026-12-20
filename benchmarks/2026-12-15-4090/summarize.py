"""Read the recorded run, no GPU or additional packages needed."""
import json
import re
import sys
from pathlib import Path
from statistics import median

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "build/recorded/2026-12-15-4090"

def read(name):
    return (root / name).read_text().splitlines()

def rows(name):
    return list(map(json.loads, read(name + ".jsonl")))

native = rows("native") + rows("long")
print("native: mode, prompt, cached, n, median TTFT ms, decode tok/s, matches any off hash")
for tag in "SAFL":
    off = {r["sha"] for r in native if r["tag"] == tag and r["label"] == "off"}
    for mode in (["off"] if tag == "S" else ["off", "ram", "disk"]):
        batch = [r for r in native if r["tag"] == tag and r["label"] == mode]
        assert len(batch) == (5 if mode != "off" and tag == "A" else 3)
        assert len({(r["prompt"], r["cached"], r["generated"]) for r in batch}) == 1
        print(mode, batch[0]["prompt"], batch[0]["cached"], len(batch),
              *[round(median(r[k] for r in batch), 2) for k in ("ttft_ms", "decode")],
              sum(r["sha"] in off for r in batch))

for test in ["trace", "warm"]:
    a, b, c, x, y, z, seed, disk = [r for r in rows(test) if r["n"] == 1115]
    print(test, "device bytes", z["device_bytes_compared"], disk["device_bytes_compared"],
          "ID equality off A/A, B/B, ram A/A, file A/A, all A:",
          a["ids"] == c["ids"], b["ids"] == y["ids"], x["ids"] == z["ids"],
          seed["ids"] == disk["ids"], a["ids"] == c["ids"] == x["ids"] == z["ids"] == seed["ids"] == disk["ids"])

print("Strata: prompt, median prefill s, median decode tok/s, min-max tok/s")
for name in ("ultra-int8", "ultra-fp16", "code-int8", "code-fp16"):
    print(name)
    if name.startswith("ultra"):
        print("max sampled MiB", max(int(line.split(",")[1]) for line in read(name + ".gpu")))
    groups = {}
    for line in read(name + ".log"):
        m = re.fullmatch(r"prompt (\d+) \((\d+) tokens\): prefill ([.\d]+) s; plain decode 100 tokens [.\d]+ s \(([.\d]+) tok/s\)", line)
        if m and int(m[1]):
            groups.setdefault(int(m[2]), []).append((float(m[3]), float(m[4])))
    assert len(groups) == (4 if name.startswith("ultra") else 3)
    for n, batch in groups.items():
        assert len(batch) == 3
        pp, speed = zip(*batch)
        print(n, median(pp), median(speed), min(speed), max(speed))
