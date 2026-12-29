"""Rotate paired serial trials. Collect only completed results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("bin", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--agent", required=True)
parser.add_argument("--mock", action="store_true")
parser.add_argument("--gpu", default="0")
parser.add_argument("--model")
parser.add_argument("--ple")
parser.add_argument("--saves", action="store_true", help="compare runs, fill and overlap")
args = parser.parse_args()
if not args.mock and not (args.model and args.ple):
    parser.error("--model and --ple required for the GPU run")
flags = ["--mock"] if args.mock else [
    "--model", args.model, "--ple", args.ple, "--gpu", args.gpu]


def trial(name, rep=0, *, audit=False, cancel=False, agent=False):
    tag = "-audit" if audit else ""
    kind = "agent-" if agent else ""
    side = {"cold": "full"}.get(name, name)
    mode = name if name in ("cold", "full") else "regions"
    key = f"{rep:02d}-{kind}{name}{tag}" + ("-cancel" if cancel else "")
    dest = args.out / (key + ".json")
    command = [sys.executable, "-B", "tests/qsa_switch.py", str((args.bin / (side+tag)).resolve()), mode, *flags]
    if agent:
        command += ["--agent", args.agent]
    if side != "full":
        command += ["--partial"]
    if name != "cold":
        command += ["--control", str(args.out / ("00-"+kind+"cold"+tag+".json"))]
    if audit:
        command += ["--audit"]
        if mode == "regions":
            command += ["--host-profile"]
            command += ["--whole", str(args.out / ("00-"+kind+"full-audit.json"))]
    if cancel:
        command += ["--cancel"]
    start = time.monotonic()
    print("start", key, int(time.time()), flush=True)
    p = subprocess.run(command, stdout=subprocess.PIPE, timeout=110, check=True)
    r = json.loads(p.stdout)
    if audit and name == "overlap":
        for row in r["rows"]:
            if row["save"] and row.get("overlap_ns", -1) < 0:
                raise ValueError("expected worker save, saw missing event or serial fallback")
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(p.stdout)
    os.replace(tmp, dest)
    print("done", key, round(time.monotonic()-start, 2), "hits", [v["hit"] for v in r["rows"]],
          "sum_ms", round(sum(v.get("ttft_us", 0) for v in r["rows"])/1000, 2), flush=True)


orders = (
    (("runs", "fill", "overlap"), ("overlap", "fill", "runs"), ("fill", "runs", "overlap"))
    if args.saves else
    (("base", "batch", "direct", "runs"), ("runs", "direct", "batch", "base"),
     ("direct", "base", "runs", "batch"))
)
args.out.mkdir()
for agent in (False, True):
    for name in ("cold", "full", *orders[0]):
        trial(name, audit=True, agent=agent)
    trial("cold", agent=agent)
trial(orders[0][-1], audit=True, cancel=True)
for i, order in enumerate(orders, 1):
    for agent in (False, True):
        for name in order:
            trial(name, i, agent=agent)
print("complete", flush=True)
