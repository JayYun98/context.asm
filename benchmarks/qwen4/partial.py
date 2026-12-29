"""Audit indexed QSA captures and rotate uninstrumented pairs on one idle device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def engine(name, audit, mock):
    base = "prefix-paged" if name == "full" else "regions-prefix"
    folder = base + ("-fixture" if mock else "")
    folder += "-2-qsa" if name == "full" else "-qsa"
    if name in ("partial", "stream"):
        folder += "-partial"
    if name == "stream":
        folder += "-stream"
    if audit:
        folder += "-audit"
    return Path("llm-asm/build") / folder / ("mock" if mock else "qwen35")


def trial(args, name, rep=0, *, audit=False, cancel=False, agent=False):
    tag = "-audit" if audit else ""
    kind = "agent-" if agent else ""
    side = {"cold": "full", "policy": "partial"}.get(name, name)
    mode = name if name in ("cold", "full", "policy") else "regions"
    key = f"{rep:02d}-{kind}{name}{tag}" + ("-cancel" if cancel else "")
    path = args.out / (key + ".json")
    cmd = [sys.executable, "-B", "tests/qsa_switch.py", engine(side, audit, args.mock), mode]
    cmd += ["--mock"] if args.mock else ["--model", args.model, "--ple", args.ple,
                                         "--gpu", str(args.gpu)]
    if agent:
        cmd += ["--agent", args.agent or "fixture"]
    if side in ("partial", "stream"):
        cmd += ["--partial"]
    if name != "cold":
        cmd += ["--control", args.out / f"00-{kind}cold{tag}.json"]
    if audit:
        cmd += ["--audit"]
        if mode in ("regions", "policy"):
            cmd += ["--whole", args.out / f"00-{kind}full-audit.json"]
    if cancel:
        cmd += ["--cancel"]
    raw = subprocess.check_output(cmd)
    rows = json.loads(raw)["rows"]
    path.write_bytes(raw)
    if audit:
        print(key, "verified", len(rows), "requests", flush=True)
    else:
        print(key, "TTFT sum ms", sum(r["ttft_us"] for r in rows) / 1000, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--mock", action="store_true")
    cli.add_argument("--model", type=Path)
    cli.add_argument("--ple", type=Path)
    cli.add_argument("--agent", type=Path)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    inputs = (args.model, args.ple, args.agent)
    if args.gpu < 0 or (any(inputs) if args.mock else not all(p and p.is_file() for p in inputs)):
        cli.error("use --mock or supply --model, --ple and --agent; GPU must be nonnegative")
    for side in ("full", "copy", "partial", "stream"):
        for audit in (True, False):
            binary = engine(side, audit, args.mock)
            if not binary.is_file():
                cli.error(f"missing {binary}")
    args.out.mkdir()
    for agent in (False, True):
        for name in ("cold", "full", "copy", "partial", "stream"):
            trial(args, name, audit=True, agent=agent)
        trial(args, "cold", agent=agent)
    trial(args, "policy", audit=True)
    trial(args, "partial", audit=True, cancel=True)
    order = ["copy", "partial", "stream"]
    for i in range(3):
        for agent in (False, True):
            for name in order[i:] + order[:i]:
                trial(args, name, i + 1, agent=agent)
            if not agent:
                trial(args, "policy", i + 1)


if __name__ == "__main__":
    main()
