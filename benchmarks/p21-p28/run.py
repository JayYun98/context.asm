#!/usr/bin/env python3
"""Collect a complete local CPU comparison without downloading models or engines."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def run(*args):
    subprocess.run([sys.executable, "-B", *map(str, args)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="new results directory")
    p.add_argument("--baseline", type=Path, required=True, help="pre-change, cache-off runner")
    p.add_argument("--binary", type=Path, default=ROOT / "build/ctx-llama")
    p.add_argument("--probe", type=Path, default=ROOT / "build/ctx-probe")
    p.add_argument("--models", type=Path, nargs=3, metavar=("STORIES", "MAMBA", "QWEN"), required=True)
    p.add_argument("--seconds", type=int, default=0, help="minimum duration of the pressure phase")
    p.add_argument("--request-seconds", type=int, default=0, help="minimum time inside pressure requests")
    p.add_argument("--full-grid", action="store_true", help="run all 16 layouts per profile")
    p.add_argument("--scratch", type=Path, help="use an existing tmpfs for pressure tests only")
    args = p.parse_args()
    output = args.directory
    if output.exists() or min(args.seconds, args.request_seconds) < 0:
        p.error("choose a new directory and a nonnegative duration")
    if args.scratch and not args.scratch.is_dir():
        p.error("the scratch directory must already exist")
    for path in [args.baseline, args.binary, args.probe, *args.models]:
        if not path.is_file():
            p.error(f"missing file: {path}")
    for sub in ["receipts", "timing", "sharing", "branch", "probe", "prefix"]:
        (output / sub).mkdir(parents=True)
    stories, mamba, qwen = args.models
    models = {"stories": stories, "mamba": mamba, "qwen35": qwen, "qwen35-chunk": qwen}
    for tag, model in models.items():
        print(f"Certifying {tag}", flush=True)
        receipt = output / "receipts" / f"{tag}.json"
        policy = "chunk32" if tag.endswith("-chunk") else "auto"
        run(ROOT / "tools/ctx", "certify", args.binary, model, "--boundary", policy,
            "--report", receipt)
        run(HERE / "benchmark.py", receipt, output / "timing" / f"{tag}.json.gz",
            "--binary", args.binary, "--model", model, "--baseline", args.baseline)

    for tag, model in models.items():
        if tag in ("stories", "mamba"):
            run(ROOT / "tools/ctx", "certify", args.binary, model, "--boundary", "chunk32",
                "--report", output / "prefix" / f"{tag}.json")
        if not tag.endswith("-chunk"):
            run(HERE / "sharing.py", output / "sharing" / f"{tag}.json",
                "--binary", args.binary, "--model", model)
            run(HERE / "branch.py", output / "sharing" / f"{tag}.json",
                output / "branch" / f"{tag}.json.gz", "--binary", args.binary, "--model", model)
        run(HERE / "probe.py", output / "receipts" / f"{tag}.json", output / "probe" / f"{tag}.json",
            "--binary", args.probe, "--model", model)

    limits = ["--request-seconds", args.request_seconds]
    if args.full_grid:
        limits.append("--full-grid")
    run(HERE / "endurance.py", output / "pressure.json.gz", "--receipts", output / "receipts",
        "--binary", args.binary, "--models", *args.models, "--seconds", args.seconds,
        *limits, *(["--scratch", args.scratch] if args.scratch else []))
    run(HERE / "report.py", output, "--min-seconds", args.seconds, *limits)


if __name__ == "__main__":
    main()
