"""Replay two processes, including the first captures, on the Stories15M CPU profile."""
import argparse
from collections import Counter
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from ctx_workload import A, B, EXT

PROMPT = {"A": A, "B": B, "X": EXT, "M": A.replace("wooden", "blue"), "E": "Tree " + A}
PHASES = ("AABAXMEA", "AX")
STEPS = 16
PAGED = ["--paged", "--io", "worker"]
MULTI = [*PAGED, "--checkpoint-at", "32", "--tier-costs", "1", "3", "1000", "--admit", "2", "3", "1"]
PROFILES = {
    "off": [],
    "one-slot": [*PAGED, "--slots", "1"],
    "last-cut": PAGED,
    "multi": MULTI,
    "file": [*MULTI, "--ram-bytes", "0"],
}
# Depend on the pinned tokenizer. A has 142 tokens, B has 38, X has 161.
EXPECTED = {
    "off": [0] * 10,
    "one-slot": [0, 128, 0, 0, 128, 0, 0, 0, 128, 128],
    "last-cut": [0, 128, 0, 128, 128, 0, 0, 128, 128, 160],
    "multi": [0, 128, 0, 128, 128, 32, 0, 128, 128, 160],
}
EXPECTED["file"] = EXPECTED["multi"]


def trace(binary, model, profile):
    workers = []
    with tempfile.TemporaryDirectory() as store:
        for phase in PHASES:
            cmd = [binary, model, "-" if profile == "off" else store, str(STEPS), "switch",
                   "--boundary", "chunk32", *PROFILES[profile]]
            start = perf_counter_ns()
            proc = subprocess.run(cmd, input="".join(PROMPT[k] + "\n" for k in phase),
                                  text=True, stdout=subprocess.PIPE, timeout=240, check=True)
            wall = (perf_counter_ns() - start) // 1000
            rows = [json.loads(line) for line in proc.stdout.splitlines()]
            if len(rows) != len(phase):
                raise ValueError("incomplete trace")
            workers.append({"wall_us": wall, "rows": rows})
    return workers


def verify(profile, workers, cold):
    rows = [r for w in workers for r in w["rows"]]
    if len(rows) != len(cold) or [len(w["rows"]) for w in workers] != list(map(len, PHASES)):
        raise ValueError("wrong worker boundaries")
    if [r["reused"] for r in rows] != EXPECTED[profile]:
        raise ValueError((profile, "unexpected cuts", [r["reused"] for r in rows]))
    for i, (r, control) in enumerate(zip(rows, cold)):
        n = r["reused"]
        source = "off" if profile == "off" else "cold"
        if n:
            after_restart = i >= len(PHASES[0]) and (i == len(PHASES[0]) or profile != "one-slot")
            source = "file" if profile == "file" or after_restart else "ram"
        if (r["source"] != source or bool(r["restored_bytes"]) != bool(n) or r["disk_status"] or
                r["prompt_tokens"] != control["prompt_tokens"] or r["boundary"] != "chunk32" or
                r["prefill_tokens"] + n != r["prompt_tokens"] or
                r["ids"] != control["ids"] or len(r["ids"]) != STEPS or
                (profile in ("multi", "file") and r["plan"]["tokens"] != n)):
            raise ValueError((profile, i, source, r["source"], r["ids"], control["ids"]))
    m = Counter()
    for worker in workers:
        m.update(worker["rows"][-1].get("cache", {}))
    if profile != "off" and (not m["read_bytes"] or not m["written_bytes"] or
                             m["reused_tokens"] != sum(EXPECTED[profile]) or
                             (profile == "one-slot" and not m["evictions"])):
        raise ValueError((profile, "wrong cache counters", m))
    return {"wall_us": sum(w["wall_us"] for w in workers),
            "trace_us": sum(r["generation_us"] for r in rows),
            "ttft_us": [r["ttft_us"] for r in rows],
            "capture_us": sum(r["capture_us"] for r in rows),
            "lookup_us": sum(r["lookup_us"] for r in rows),
            "read_bytes": m["read_bytes"], "written_bytes": m["written_bytes"],
            "evictions": m["evictions"], "reused_tokens": sum(EXPECTED[profile])}


def report(path):
    lines = iter(path.read_text().splitlines())
    meta = json.loads(next(lines))
    data = {name: [] for name in PROFILES}
    reference = {}
    for line in lines:
        record = json.loads(line)
        cold = [r for w in record["off"] for r in w["rows"]]
        for key, row in zip("".join(PHASES), cold):
            expected = reference.setdefault(key, (row["ids"], row["prompt_tokens"]))
            if (row["ids"], row["prompt_tokens"]) != expected:
                raise ValueError(("unstable control", key))
        for name in PROFILES:
            data[name].append(verify(name, record[name], cold))
    if not data["off"] or len(data["off"]) != meta["trials"]:
        raise ValueError("incomplete trials")
    print(json.dumps(meta))
    for name, trials in data.items():
        latencies = sorted(x for trial in trials for x in trial["ttft_us"])
        stats = {k: median(t[k] for t in trials) for k in trials[0] if k != "ttft_us"}
        stats["p50_us"] = median(latencies)
        stats["p95_us"] = latencies[ceil(len(latencies) * .95) - 1]
        print(name, json.dumps(stats))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("path", type=Path)
    cli.add_argument("--run", nargs=2, metavar=("DRIVER", "MODEL"))
    cli.add_argument("--trials", type=int, default=5)
    args = cli.parse_args()
    if args.run:
        if args.trials < 1:
            cli.error("expected positive trial count")
        names = list(PROFILES)
        with args.path.open("x") as out:
            sums = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in args.run]
            print(json.dumps({"trials": args.trials, "binary": sums[0], "model": sums[1]}), file=out)
            for i in range(args.trials):
                j = i % len(names)
                trials = {k: trace(*args.run, k) for k in names[j:] + names[:j]}
                print(json.dumps(trials, separators=(",", ":")), file=out, flush=True)
                cold = [r for w in trials["off"] for r in w["rows"]]
                for name in names:
                    verify(name, trials[name], cold)
    report(args.path)


if __name__ == "__main__":
    main()
