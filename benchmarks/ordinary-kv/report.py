"""Validate matrix coverage and summarize run.py JSONL. Supply the same case flags."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from run import describe, matrix, phases, read_evidence, valid_counter


def validate(args, cases, reads=None):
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
        store, size, pct, n, trial, phase = k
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
            io = (values["read_bytes"], values["write_bytes"])
            if (values["phase"] != op or values["ns"] <= 0 or values["cpu_us"] < 0 or
                    not all(map(valid_counter, io))):
                raise ValueError(("invalid measurement", k, op))
            if op == "reopen":
                count = values["read_bytes"]
                evidence = read_evidence(count, size)
                if r.get("read_evidence", evidence) != evidence:
                    raise ValueError(("inconsistent read evidence", k))
                if reads is not None:
                    advice = r.get("advice", "unknown") if phase == "advised" else "-"
                    reads.append((store, size, pct, trial, phase, advice, count, evidence))
            groups[size, pct, n, phase, op, store].append((values, r["peak_kib"]))
    if expected:
        raise ValueError(("incomplete matrix", len(expected), next(iter(expected))))
    return groups


def verify_reads(reads):
    print("Worker /proc/self/io deltas only; no file or device attribution.", file=sys.stderr)
    print("store payload_bytes append% trial run advice reopen_read_bytes evidence result",
          file=sys.stderr)
    failed = 0
    for store, size, pct, trial, phase, advice, count, evidence in reads:
        expected = "zero" if phase == "warm" else "at_least_payload"
        ok = evidence == expected
        failed += not ok
        print(store, size, pct, trial, phase, advice, count if count is not None else "NA",
              evidence, "pass" if ok else "fail", file=sys.stderr)
    print(f"Worker read volume: {len(reads)} checked, {failed} failed", file=sys.stderr)
    if failed:
        raise SystemExit(1)


def median_mib(rows, key):
    counts = [v[key] for v, _ in rows]
    return None if None in counts else median(counts)/2**20


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("--verify-reads", action="store_true",
                     help="require zero warm and at least payload-sized advised reopen "
                          "read_bytes in every trial; show worker deltas on stderr")
    args, cases = matrix(cli)
    reads = [] if args.verify_reads else None
    groups = validate(args, cases, reads)
    print("MiB append% catalog run phase store n median_ms min_ms max_ms "
          "cpu_ms read_MiB written_MiB process_peak_MiB")
    for (size, *key), rows in sorted(groups.items()):
        times = [v["ns"]/1e6 for v, _ in rows]
        cpu = median(v["cpu_us"] for v, _ in rows)/1e3
        io = [median_mib(rows, k) for k in ("read_bytes", "write_bytes")]
        peak = max(h for _, h in rows)/1024
        stats = [median(times), min(times), max(times), cpu, *io, peak]
        print(size/2**20, *key, len(rows), *("NA" if v is None else round(v, 3) for v in stats))
    if args.verify_reads:
        verify_reads(reads)


if __name__ == "__main__":
    main()
