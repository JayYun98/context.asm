"""Check every position, including tokens after the first mismatch."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import sys

ENGINES = ("context", "maya", "llama", "strata-q5")
ORDER = ["warmup"] + ["prose", "code"] * 3


def read(path, engine, cases):
    process = "cache" if engine in ("context-ram", "context-ssd") else engine
    if (path / (process + ".exit")).read_text().strip() != "0":
        raise ValueError(f"{engine}: failed process")
    items = [json.loads(s) for s in (path / (engine + ".jsonl")).read_text().splitlines()]
    order = {"context-ram": ["prose", "prose"], "context-ssd": ["prose"]}.get(engine, ORDER)
    if [r["case"] for r in items] != order:
        raise ValueError(f"{engine}: missing, extra or out-of-order trial")
    for i, r in enumerate(items):
        ids = cases[r["case"]]["ids"]
        n = 8 if r["case"] == "warmup" else 32
        hit = engine == "context-ssd" or (engine == "context-ram" and i == 1)
        expected = len(ids)-1 if hit else 0
        if (r["engine"] != engine or r["trial"] != i or r["input"] != ids or not ids
                or len(r["output"]) != n or r["reused"] != expected
                or not all(type(t) is int and 0 <= t < 129280 for t in r["output"])
                or any(not isfinite(r[k]) or r[k] <= 0 for k in ("ttft_ms", "decode_ms", "tok_s"))
                or not isclose(r["tok_s"], (n-1)*1000/r["decode_ms"])):
            raise ValueError(f"{engine} trial {i}: invalid trace")
    return items


def measure(values):
    return f"{median(values):.2f} [{min(values):.2f}, {max(values):.2f}]"


def parity(a, b):
    if a["input"] != b["input"] or len(a["output"]) != len(b["output"]):
        raise ValueError("unequal workload")
    diff = [(i+1, x, y) for i, (x, y) in enumerate(zip(a["output"], b["output"])) if x != y]
    return len(a["output"]) - len(diff), diff[:1]

def main(path):
    cases = json.loads((path / "prompts.json").read_text())
    reference = read(path, "context", cases)[1:]
    exact = True
    for engine in ENGINES:
        trials = read(path, engine, cases)[1:]
        for case in ("prose", "code"):
            rows = [r for r in trials if r["case"] == case]
            print(engine, case, "n=3 TTFT ms", measure([r["ttft_ms"] for r in rows]),
                  "tok/s", measure([r["tok_s"] for r in rows]),
                  "distinct outputs", len({tuple(r["output"]) for r in rows}))
        if engine == "context":
            continue
        matches = [parity(a, b) for a, b in zip(reference, trials)]
        total = sum(len(t["output"]) for t in trials)
        equal = sum(n for n, _ in matches)
        exact &= equal == total
        print("vs context", engine, f"{equal}/{total}", "first mismatches (1-based trial, position, IDs)",
              [(i+1, *d[0]) for i, (_, d) in enumerate(matches) if d])
    cold, ram = read(path, "context-ram", cases)
    disk, = read(path, "context-ssd", cases)
    for name, r in [("cold", cold), ("ram", ram), ("ssd", disk)]:
        n, diff = parity(reference[0], r)
        print("checkpoint", name, "reused", r["reused"], "vs context", n, "first mismatch", diff)
        exact &= not diff
    for kind, tier in (("ram", 1), ("ssd", 2)):
        log = (path / f"context-{kind}.log").read_text()
        if f"restore tier={tier} " not in log:
            raise ValueError(f"no verified {kind} restore")
    print("full sequence equality:", exact)
    return 0 if exact else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
