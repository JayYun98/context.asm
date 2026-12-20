#!/usr/bin/env python3
"""Interleaved generation benchmark. Reject bad evidence before summarizing."""
import argparse
import collections
import gzip
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "bindings/python")]
from ctx_cert import check_response, execute, integer, require, same_ids, sha256, verify

SCHEMA = "context.asm/paired-replay/1"
MODES = ("off", "v1", "paged", "file", "mixed", "ahead")
TAGS = "ABAA"
SOURCES = {
    "off": ["off"] * 4,
    "v1": ["cold", "cold", "file", "ram"],
    "paged": ["cold", "cold", "ram", "ram"],
    "file": ["cold", "cold", "file", "file"],
    "mixed": ["cold", "cold", "file", "mixed"],
    "ahead": ["cold", "cold", "ram", "ram"],
    "restart": ["file"],
}


def flags(mode, boundary, ram):
    recipe = [] if boundary == "suffix" else ["--boundary", boundary]
    if mode in ("v1", "off"):
        return recipe
    return recipe + ["--paged", "--ram-bytes", str({
        "paged": 128 << 20, "restart": 128 << 20, "file": 0, "mixed": 65536, "ahead": ram
    }[mode])] + (["--lookahead"] if mode == "ahead" else [])


def order(index):
    i = index % len(MODES)
    return MODES[i:] + MODES[:i]


def controls(cert):
    verify(cert)
    off = cert["runs"]["off"]
    upper = max(row["saved_bytes"] for row in cert["runs"]["v1"][:2])
    return {"A": off[0], "B": off[1]}, ((upper + 65535) // 65536) * 65536


def validate_run(group, mode, cert, ref, ram):
    boundary = cert["boundary"]
    require(isinstance(group, dict) and group.get("mode") == mode and
            group.get("flags") == flags(mode, boundary, ram), f"{mode}: mode/flag mismatch")
    rows = group.get("rows")
    require(isinstance(rows, list) and len(rows) == len(SOURCES[mode]), f"{mode}: missing rows")
    require(integer(group.get("wall_us"), 1), "missing subprocess time")
    for i, (row, tier, tag) in enumerate(zip(rows, SOURCES[mode], TAGS)):
        label = f"{mode} {tag}[{i}]"
        check_response(row, label, cert["steps"], ref[tag])
        require(row["boundary"] == boundary and row["source"] == tier,
                f"{label}: expected {tier}, got {row['source']}")
        reuse = 0 if tier in ("cold", "off") else ref[tag]["target"]
        require(row["reused"] == reuse, f"{label}: unexpected reuse")
        if reuse:
            require(row["restored_bytes"] == cert["runs"]["v1"][0]["saved_bytes"],
                    f"{label}: restored size changed")
        require(row["prefetched"] == (reuse if mode == "ahead" and i == 2 else 0),
                f"{label}: unexpected async result")
        require(bool(row["saved_bytes"]) == (tier == "cold"), f"{label}: incorrect capture")
        if tier == "cold":
            require(row["saved_bytes"] == cert["runs"]["v1"][i]["saved_bytes"],
                    f"{label}: checkpoint size changed")
        if mode not in ("off", "v1"):
            stats = row.get("cache", {})
            require(stats.get("ram_limit") == int(group["flags"][-2 if mode == "ahead" else -1])
                    and stats["ram_bytes"] <= stats["ram_limit"] and
                    stats["storage_bytes"] <= stats["storage_limit"] and not stats["rejected"],
                    f"{label}: budget or page validation error")
            require(stats["requests"] == i + 1 and
                    stats["reused_tokens"] == sum(r["reused"] for r in rows[:i + 1]),
                    f"{label}: incorrect lookup count")
            if mode == "ahead" and i == 2:
                require(stats["worker_reads"] or stats["ring_reads"], "missing prefetch read")
    require(group["wall_us"] >= sum(r["generation_us"] for r in rows), "impossible wall time")


def validate(doc, cert):
    ref, ram = controls(cert)
    require(doc.get("schema") == SCHEMA and doc.get("rounds") == len(doc["runs"])
            and integer(doc["rounds"], len(MODES)) and doc["rounds"] % len(MODES) == 0,
            "expected complete balanced rotations")
    for name in ("steps", "boundary", "prompts_sha256", "model_sha256", "binary_sha256"):
        require(doc.get(name) == cert[name], f"{name} changed between certification and timing")
    old = doc.get("baseline_off")
    if cert["boundary"] != "chunk32":
        require(isinstance(old, list) and len(old) == len(TAGS) and
                len(doc.get("baseline_sha256", "")) == 64, "missing independent baseline")
        for i, (row, tag) in enumerate(zip(old, TAGS)):
            require(row["source"] == "off" and row["prompt_tokens"] == ref[tag]["prompt_tokens"]
                    and row["text"] == ref[tag]["text"] and row["reused"] == 0, "wrong off control")
            same_ids(f"pre-change baseline {tag}[{i}]", row["ids"], ref[tag]["ids"])
    for index, group in enumerate(doc["runs"]):
        schedule = [value for mode in order(index)
                    for value in ([mode, "restart"] if mode == "paged" else [mode])]
        require(len(group) == len(schedule), f"round {index + 1}: wrong number of modes")
        for run, mode in zip(group, schedule):
            validate_run(run, mode, cert, ref, ram)


def run(args, cert):
    ref, ram = controls(cert)
    require(args.rounds >= len(MODES) and args.rounds % len(MODES) == 0,
            "rounds must be a positive multiple of six")
    require(sha256(args.binary) == cert["binary_sha256"] and sha256(args.model) == cert["model_sha256"],
            "run ctx certify first with this exact binary and model")
    doc = {k: cert[k] for k in ("model", "steps", "boundary", "model_sha256",
                                "binary_sha256", "prompts_sha256")}
    doc.update(schema=SCHEMA, rounds=args.rounds, runs=[])
    if cert["boundary"] != "chunk32":
        require(args.baseline is not None, "supply --baseline for an independent unsplit control")
        doc["baseline_sha256"] = sha256(args.baseline)
        doc["baseline_off"] = execute(args.baseline, args.model, "-", cert["steps"], TAGS)
        for row, tag in zip(doc["baseline_off"], TAGS):
            same_ids("pre-change baseline", row["ids"], ref[tag]["ids"])

    def measure(mode, path):
        switches = flags(mode, cert["boundary"], ram)
        started = time.perf_counter_ns()
        result = execute(args.binary, args.model, path, cert["steps"],
                         "A" if mode == "restart" else TAGS, switches)
        elapsed = (time.perf_counter_ns() - started) // 1000
        group = {"mode": mode, "flags": switches, "wall_us": elapsed, "rows": result}
        validate_run(group, mode, cert, ref, ram)
        return group

    for index in range(args.rounds):
        groups = []
        for mode in order(index):
            with tempfile.TemporaryDirectory(prefix="ctx-pair-") as directory:
                groups.append(measure(mode, "-" if mode == "off" else directory))
                if mode == "paged":
                    groups.append(measure("restart", directory))
            print(f"{cert['model']} round {index+1}/{args.rounds}: {mode} passed", flush=True)
        doc["runs"].append(groups)
        atomic_save(args.output, doc)
    validate(doc, cert)
    return doc


def atomic_save(dest, doc):
    blob = gzip.compress(json.dumps(doc, separators=(",", ":")).encode(), mtime=0)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
        f.write(blob)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, dest)


def summary(doc, cert):
    validate(doc, cert)
    samples = collections.defaultdict(list)
    wall = collections.defaultdict(list)
    matched, reads = 0, 0
    for run in doc["runs"]:
        for group in run:
            mode, rows = group["mode"], group["rows"]
            wall[mode].append(group["wall_us"])
            matched += sum(len(row["ids"]) for row in rows if row["reused"])
            reads += sum(row["reused"] > 0 for row in rows)
            if mode == "restart":
                samples["restart"].append(rows[0])
            else:
                samples[mode].append(rows[2])
                if mode in ("v1", "paged"):
                    samples[mode+"-cold"].append(rows[0])
                    samples[mode+"-repeat"].append(rows[3])
                if mode == "mixed":
                    samples["mixed-hit"].append(rows[3])
    print(f"{doc['model']} / {doc['boundary']}   {reads} restores   {matched:,} matching IDs")
    print("Mode                 TTFT ms [range]     Decode tok/s   Request ms   Group s")
    median = statistics.median
    for mode, rows in samples.items():
        first = [r["ttft_us"]/1000 for r in rows]
        rate = median(r["decode_tps"] for r in rows)
        total = median(r["generation_us"] / 1000 for r in rows)
        process = f"{median(wall[mode])/1e6:9.3f}" if mode in wall else ""
        print(f"{mode:13} {median(first):9.3f} [{min(first):8.3f}, {max(first):8.3f}]"
              f" {rate:9.2f} {total:12.2f} {process:>9}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cert", type=Path)
    parser.add_argument("output", type=Path, help="compressed JSON (.json.gz)")
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    cert = json.loads(args.cert.read_text())
    if args.binary or args.model:
        if not (args.binary and args.model) or args.output.exists():
            parser.error("supply a binary, model and unused output path")
        args.binary = args.binary.resolve()
        if args.baseline:
            args.baseline = args.baseline.resolve()
        doc = run(args, cert)
    else:
        doc = json.loads(gzip.decompress(args.output.read_bytes()))
    summary(doc, cert)


if __name__ == "__main__":
    main()
