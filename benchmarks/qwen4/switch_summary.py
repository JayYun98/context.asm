"""Recheck and summarize verified Qwen4 switch JSONL files (hardware only)."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from math import ceil
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from qwen4_switch import MODES, PHASES, audit_calls, expected


def samples(path):
    result = []
    if path.exists():
        for line in path.read_text().splitlines():
            ts, mib, busy, _ = line.split(", ")
            utc = datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
            result.append((int(utc.timestamp() * 1e9), int(mib), int(busy)))
    return result


def summarize(paths):
    reference, signatures, seen, audited = {}, {}, set(), set()
    series, telemetry, phases = (defaultdict(list) for _ in range(3))
    for path in paths:
        monitor = samples(path.with_name("monitor.csv"))
        for line in path.read_text().splitlines():
            run = json.loads(line)
            if "cancel_after" in run:
                raise ValueError("cancellation diagnostics are not complete switch traces")
            if run["mock"] or set(run["profiles"]) != set(MODES):
                raise ValueError("expected all six hardware modes")
            groups, audit = run.get("groups", 270), run["audit"]
            side = run.get("side", run["binary_sha256"]).removesuffix("-audit")
            batch = (side, groups, run["steps"])
            trial = (*batch, audit, run["trial"])
            if trial in seen or signatures.setdefault((*batch, audit), run["binary_sha256"]) != run["binary_sha256"]:
                raise ValueError("duplicate trial or mixed binaries")
            seen.add(trial)
            counts = {r["prompt"]: r["tokens"] for r in run["profiles"]["off"]["requests"]}
            if set(counts) != set("ABCDX") or min(counts.values()) <= 512:
                raise ValueError("incomplete or short control")
            for mode, profile in run["profiles"].items():
                rows = profile["requests"]
                if any(r.get("cancelled") for r in rows):
                    raise ValueError("interrupted request in a complete switch trace")
                keys = "".join(r["prompt"] for r in rows)
                if keys != "".join(PHASES) or [r["cached"] for r in rows] != expected(mode, counts, 512):
                    raise ValueError((trial, mode, "order or READY mismatch"))
                for i, r in enumerate(rows):
                    key = (groups, run["steps"], r["prompt"])
                    value = (r["tokens"], r["pieces"], r["sha256"])
                    if (reference.setdefault(key, value) != value or
                            r["worker"] != int(i >= len(PHASES[0])) or not 0 < r["pieces"] <= run["steps"]):
                        raise ValueError((trial, mode, i, "different tokenization or pieces"))
                    if audit:
                        audit_calls(mode, i, counts, 512, r["cached"], r, r["prompt"])
                        ids = r["ids"]
                        if (len(ids) != r["pieces"] or any(k < 0 for k in ids) or
                                reference.setdefault(("ids", *key), ids) != ids):
                            raise ValueError((trial, mode, i, "ID or readback mismatch"))
                        if r["device_bytes"]:
                            size_key = ("bytes", r["cached"])
                            if reference.setdefault(size_key, r["device_bytes"]) != r["device_bytes"]:
                                raise ValueError("inconsistent device span")
                        audited.add((trial, mode, i))
                    elif not 0 <= r["begin_us"] <= r["ttft_us"] <= r["request_us"]:
                        raise ValueError("inconsistent request timing")
                group = (*batch, mode)
                if audit:
                    phases[group].extend(rows)
                else:
                    series[group].append(profile)
                    if monitor and "span" in run:
                        lo, hi = run["span"][mode]
                        subset = [(mib, busy) for t, mib, busy in monitor if lo <= t < hi]
                        if not subset:
                            raise ValueError("no UTC device samples in this interval")
                        telemetry[group].append((max(x[0] for x in subset),
                                                 (hi-lo) / 1e9 * sum(x[1] for x in subset) / (100*len(subset))))
    if not seen:
        raise ValueError("no verified trials")
    print("audit requests", len(audited), "readbacks", sum(r["device_bytes"] > 0
                                                        for rows in phases.values() for r in rows))
    print("device bytes by cut", {k[1]: v for k, v in reference.items() if k[0] == "bytes"})
    print("TTFT ms first / repeat / switch / evicted / restart / extension / p50 / p95 / sum; "
          "worker seconds; host peak KiB; sampled VRAM MiB, busy seconds")
    for group, profiles in sorted(series.items()):
        streams = [p["requests"] for p in profiles]
        pooled = sorted(r["ttft_us"] for rows in streams for r in rows)
        by_pos = [median(rows[i]["ttft_us"] for rows in streams) for i in (0, 1, 3, 7, 8, 9)]
        times = by_pos + [median(pooled), pooled[ceil(.95*len(pooled))-1],
                          median(sum(r["ttft_us"] for r in rows) for rows in streams)]
        wall = median(sum(p["wall_us"]) for p in profiles) / 1e6
        hwm = max(r.get("worker_peak_kib", 0) for rows in streams for r in rows)
        device = telemetry[group]
        gpu = [max(t[0] for t in device), round(median(t[1] for t in device), 2)] if device else []
        print(*group, len(streams), *(round(t/1000, 2) for t in times), round(wall, 3), hwm, *gpu)
    for group, rows in sorted(phases.items()):
        if group[-1] in ("ram", "combined-file"):
            print(*group, "audit first put ns", rows[0]["calls"]["put_ns"],
                  "switch match ns", rows[3]["calls"]["match_ns"],
                  "device bytes", rows[3]["device_bytes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path, nargs="+")
    summarize(cli.parse_args().runs)
