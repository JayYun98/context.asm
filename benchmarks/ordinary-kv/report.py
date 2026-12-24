"""Validate matrix coverage and summarize run.py JSONL. Supply the same case flags."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from run import describe, matrix, phases


def validate(args, cases):
    expected = {}
    for size, pct, n in cases:
        for store in ("context", args.store):
            for trial in range(args.trials):
                case = describe(store, size, pct, n, trial, args.single_cut)
                for phase in (("write", "warm") if n else ("write", "warm", "advised")):
                    expected[store, case["bytes"], pct, n, trial, phase] = case
    groups = defaultdict(list)
    for line in args.input.read_text().splitlines():
        r = json.loads(line)
        k = tuple(r[f] for f in ("store", "bytes", "percent", "catalog", "trial", "run"))
        case = expected.pop(k, None)
        if case is None or any(r[f] != v for f, v in case.items()):
            raise ValueError(("duplicate or inconsistent case", k))
        store, size, pct, n, _, phase = k
        if set(r["stats"]) != phases(n, pct, phase) or r["peak_kib"] <= 0:
            raise ValueError(("missing measurement", k))
        cuts = []
        if phase == "write":
            lengths = [case["tokens"]] * (n or 1)
            if pct:
                lengths.insert(0, case["tokens"] - case["added_tokens"])
            cuts = [1 if store.startswith("context") else (t+255)//256 for t in lengths]
        if r["cuts"] != cuts:
            raise ValueError(("unexpected published cuts", k, r["cuts"][:2], cuts[:2]))
        for op, values in r["stats"].items():
            if (values["phase"] != op or values["ns"] <= 0 or
                    min(values[f] for f in ("cpu_us", "read_bytes", "write_bytes")) < 0):
                raise ValueError(("invalid measurement", k, op))
            groups[size, pct, n, phase, op, store].append((values, r["peak_kib"]))
    if expected:
        raise ValueError(("incomplete matrix", len(expected), next(iter(expected))))
    return groups


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    args, cases = matrix(cli)
    groups = validate(args, cases)
    print("MiB append% catalog run phase store n median_ms min_ms max_ms "
          "cpu_ms read_MiB written_MiB process_peak_MiB")
    for (size, *key), rows in sorted(groups.items()):
        times = [v["ns"]/1e6 for v, _ in rows]
        cpu = median(v["cpu_us"] for v, _ in rows)/1e3
        io = [median(v[k] for v, _ in rows)/2**20 for k in ("read_bytes", "write_bytes")]
        peak = max(h for _, h in rows)/1024
        stats = [median(times), min(times), max(times), cpu, *io, peak]
        print(size/2**20, *key, len(rows), *(round(v, 3) for v in stats))


if __name__ == "__main__":
    main()
