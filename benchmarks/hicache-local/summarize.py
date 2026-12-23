#!/usr/bin/env python3
"""Validate a serial paired replay and report per-stage distributions."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import median

from replay import REFERENCES


def percentile(values, q):
    return sorted(values)[math.ceil(q * len(values)) - 1]


def read_pairs(path, before, after, start, trials, lengths):
    rows = defaultdict(dict)
    order = []
    for line in path.read_text().splitlines():
        r = json.loads(line)
        n, b, i = r["tokens"], r["build"], r["trial"]
        if (r["verified_bytes"] != r["kv_bytes"] or r["kv_bytes"] != n * 57344
                or not 0 < r["pages"] <= r["slots"] or r["shared_tokens"] % 16
                or (i == -1 and r["shared_tokens"]) or not 0 <= r["shared_tokens"] <= n
                or n != r["pages"] * 16 or r["replay_ms"] != r["probe_ms"] + r["fetch_ms"]
                or r["total_ms"] != r["save_ms"] + r["replay_ms"]
                or not all(0 < r[t] < math.inf for t in ("cold_ms", "save_ms", "probe_ms", "fetch_ms"))):
            raise ValueError(f"inconsistent replay {n}/{b}/{i}")
        if (not all(0 < r[k] < math.inf for k in ("maxrss_kib", "finished_ns"))
                or not all(0 <= r[k + "_cpu_ms"] < math.inf
                           for k in ("cold", "save", "probe", "fetch"))):
            raise ValueError(f"invalid resource measurements {n}/{b}/{i}")
        if b not in REFERENCES and (len(bytes.fromhex(r["build_sha256"])) != 32
                                    or not 1 <= r["hash_workers"] <= 8
                                    or not 1 <= r["group_limit"] <= 128):
            raise ValueError(f"invalid build settings {b}/{i}")
        order.append((n, i, b))
        rows[n, b][i] = r
    expected = [(n, i, b) for n in lengths for i in [-1, *range(start, start + trials)]
                for b in ((after, before) if i % 2 else (before, after))]
    if order != expected:
        raise ValueError(f"missing, unexpected or out-of-order samples: {path}")
    return rows


def summarize(series):
    out = {}
    for k in ("cold", "save", "probe", "fetch", "replay", "total"):
        durations = [r[k + "_ms"] for r in series]
        stat = dict(median=median(durations), minimum=min(durations), maximum=max(durations))
        if len(series) >= 20:
            stat["p95"] = percentile(durations, .95)
        if len(series) >= 100:
            stat["p99"] = percentile(durations, .99)
        out[k] = {key: round(value, 3) for key, value in stat.items()}
    out["cpu_ms"] = round(median(sum(r[k + "_cpu_ms"] for k in ("save", "probe", "fetch"))
                                 for r in series), 3)
    out["peak_mib"] = round(max(r["maxrss_kib"] for r in series) / 1024, 1)
    return out


def compare(base, change, metric):
    ratios = [a[metric] / b[metric] for a, b in zip(base, change)]
    out = dict(wins=sum(r > 1 for r in ratios), paired_speedup=round(median(ratios), 3),
               ratio_of_medians=round(median(r[metric] for r in base) /
                                      median(r[metric] for r in change), 3))
    if len(base) >= 20:
        rng = random.Random(42)
        samples = [median(rng.choices(ratios, k=len(ratios))) for _ in range(2000)]
        out["bootstrap95"] = [round(percentile(samples, q), 3) for q in (.025, .975)]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path, nargs="+", help="consecutive paired runs in seed order")
    ap.add_argument("--before", default="base")
    ap.add_argument("--after", default="candidate")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    ap.add_argument("--trials", type=int, required=True, help="measured pairs per length per file")
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    if (args.trials < 1 or args.start < 0 or args.before == args.after
            or len(set(args.lengths)) != len(args.lengths)):
        ap.error("expected distinct builds and lengths, positive trials and non-negative start")
    rows = defaultdict(list)
    for j, path in enumerate(args.path):
        start = args.start + j * args.trials
        wave = read_pairs(path, args.before, args.after, start, args.trials, args.lengths)
        for key, series in wave.items():
            rows[key].extend(series[i] for i in range(start, start + args.trials))
    runtime = ("threads", "torch", "numpy", "slots", "cpus")
    if len({tuple(r[k] for k in runtime) for series in rows.values() for r in series}) != 1:
        raise ValueError("unequal runtime")
    if len({r["shared_tokens"] / r["tokens"]
            for series in rows.values() for r in series}) != 1:
        raise ValueError("mixed prefix reuse")
    if len({r.get("empty_store", False) for series in rows.values() for r in series}) != 1:
        raise ValueError("mixed store lifetimes")
    for b in (args.before, args.after):
        identity = ("build_sha256", "hash_workers", "group_limit")
        if len({tuple(r.get(k) for k in identity) for n in args.lengths for r in rows[n, b]}) != 1:
            raise ValueError(f"mixed revisions or settings: {b}")
    for n in args.lengths:
        base, change = rows[n, args.before], rows[n, args.after]
        print(json.dumps(dict(tokens=n, pairs=len(base), before=summarize(base),
                              after=summarize(change), comparison=compare(base, change, "total_ms"),
                              replay_comparison=compare(base, change, "replay_ms"))))


if __name__ == "__main__":
    main()
