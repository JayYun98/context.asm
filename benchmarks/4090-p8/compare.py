"""Run a paired parity gate or benchmark, stopping at the first token mismatch."""
import json
import re
import subprocess as sp
import sys
import time
from pathlib import Path

phase, kv = sys.argv[1:]
assert phase in ("gate", "bench") and kv in ("int8", "fp16")
if phase == "bench":
    assert Path("gate-" + kv + ".ok").is_file()
options = ["--model", "ultra.strata", "--ple-gguf", "ple8.gguf", "--kv", kv,
           "--max-ctx", "131072" if kv == "int8" else "32768",
           "--chunk", "1024" if kv == "int8" else "4096", "--device", "0",
           "--vram-reserve", "1536", "--gen", "100", "--prompts", phase + ".csv"]
sizes = [len(x.split(",")) for x in Path(phase+".csv").read_text().splitlines()]
order = ["context-q4", "strata-reference"]
if kv == "fp16":
    order.reverse()
results = {}
for exe in order:
    name = phase + "-" + kv + "-" + exe
    log = Path(name+".log")
    cmd = ["out/"+exe] + options
    print(cmd, flush=True)
    with log.open("w") as f, open(name+".gpu", "w") as gpu:
        with sp.Popen(cmd, stdout=f, stderr=sp.STDOUT) as p:
            try:
                while p.poll() is None:
                    sp.run(["nvidia-smi","--query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,power.draw",
                            "--format=csv,noheader,nounits"],stdout=gpu,check=True)
                    time.sleep(1)
            finally:
                if p.poll() is None:
                    p.kill()
        assert p.returncode == 0, (name, p.returncode)
    raw = log.read_text()
    rows = [r.split() for r in raw.splitlines() if r.startswith("row ")]
    assert len(rows) == len(sizes) and re.search(r"experts gpu=[1-9]\d* host=[1-9]", raw), name
    for i, r in enumerate(rows):
        assert int(r[1]) == i and int(r[2]) == sizes[i] and len(r[6:]) == 100
        assert all(float(x)>0 for x in r[3:6])
    if exe == "context-q4":
        assert re.search(r"swaps=[1-9]", raw), name
    results[exe] = [list(map(int,r[6:])) for r in rows]
for i,(a,b) in enumerate(zip(*results.values())):
    if a != b:
        j = next(k for k in range(len(a)) if a[k] != b[k])
        raise RuntimeError((i, j, a[j], b[j]))
    if i > 3:
        assert a == results[order[0]][i-3], ("repeat drift", i)
Path(phase+"-"+kv+".ok").write_text(json.dumps(dict(rows=len(sizes), matching=len(sizes)*100))+"\n")
print("identical", len(sizes)*100, flush=True)
