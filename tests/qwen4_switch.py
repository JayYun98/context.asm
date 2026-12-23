"""Check and time the pinned Qwen4 prefix profile. See llm-asm/README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from time import monotonic_ns

from gpu_parity import run


MODES = {
    "off": ([], "disabled"),
    "vram": (["--context-vram-only"], "VRAM"),
    "ram": (["--context-host-only"], "Host"),
    "host-file": (["--context-host-only"], "Host"),
    "combined": (["--context-cache"], "enabled"),
    "combined-file": (["--context-cache"], "enabled"),
}
PHASES = ("AABABCDA", "AX")


def prompts(mock):
    if mock:
        cases = dict(zip("ABCD", [b"abcdefgh!", b"QRSTUVWX?", b"12345678.", b"ijklmnop:"]))
    else:
        cases = {key: lead + words * 270 + b"\nAnswer:" for key, lead, words in (
            ("A", b"List colors: ", b"red blue green yellow "),
            ("B", b"Count animals: ", b"cat dog bird frog "),
            ("C", b"Find cities: ", b"Rome Paris London Berlin "),
            ("D", b"Name items: ", b"chair table shelf desk "))}
    cases["X"] = cases["A"] + b" Two examples."
    return cases


def expected(mode, counts, chunk):
    def cut(k):
        return (counts[k] - 1) // chunk * chunk
    a, b = cut("A"), cut("B")
    leaf = mode in ("vram", "combined", "combined-file")
    host = mode not in ("off", "vram")
    file = mode.endswith("-file")
    extension = counts["A"] if leaf and counts["A"] % chunk == 0 else a if host else 0
    return [0, counts["A"] if leaf else a if host else 0, 0, a if host else 0,
            b if host else 0, 0, 0, a if file else 0, a if file else 0, extension]


def replay(args, mode, root):
    flags, fixture = MODES[mode]
    cmd = [args.engine.resolve(), fixture] if args.mock else [
        args.engine.resolve(), "-m", args.model.resolve(), "--ple-gguf", args.ple.resolve(),
        "--gpu", str(args.gpu), "--no-mtp", "--kv-fp16", "--max-seq", "4096",
        "--prefill-chunk", "512", "--serve-abi", *flags]
    data = prompts(args.mock)
    path = root if mode.endswith("-file") else None
    workers = []
    for phase in PHASES:
        times = []
        start = monotonic_ns()
        results = run(cmd, [b"?", *(data[k] for k in phase)], args.steps, path,
                      allow_full=True, times=times)
        wall = (monotonic_ns() - start) // 1000
        if results[0][1] or len(results) != len(phase) + 1:
            raise ValueError("unexpected warmup or incomplete phase")
        workers.append((wall, times[0], list(zip(phase, results[1:], times[1:]))))
    return workers


def verify(trial, mock):
    reference = {}
    counts = {}
    chunk = 4 if mock else 512
    for _, _, rows in trial["off"]:
        for key, (count, hit, pieces), _ in rows:
            if hit or count <= chunk or reference.setdefault(key, pieces) != pieces:
                raise AssertionError(("unstable or short control", key, count, hit))
            if counts.setdefault(key, count) != count:
                raise AssertionError(("inconsistent tokenization", key))
    report = {}
    for mode, workers in trial.items():
        expected_hits = expected(mode, counts, chunk)
        trace = []
        for wi, (_, _, rows) in enumerate(workers):
            for key, (count, hit, pieces), times in rows:
                want = expected_hits[len(trace)]
                if count != counts[key] or hit != want or pieces != reference[key]:
                    raise AssertionError((mode, wi, key, "count", count, "hit", hit, "wanted", want,
                                          "same pieces", pieces == reference[key]))
                digest = hashlib.sha256(b"".join(struct.pack("<I", len(p)) + p for p in pieces))
                row = {"worker": wi, "prompt": key, "tokens": count, "cached": hit,
                       "pieces": len(pieces), "sha256": digest.hexdigest()}
                if not mock:
                    row.update(times)
                trace.append(row)
        if len(trace) != len(expected_hits):
            raise AssertionError(("incomplete trace", mode))
        report[mode] = {"requests": trace}
        if not mock:
            report[mode].update(wall_us=[w[0] for w in workers], warmup=[w[1] for w in workers])
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("ple", type=Path, nargs="?")
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--steps", type=int, default=16)
    cli.add_argument("--trials", type=int, default=1)
    cli.add_argument("--mock", action="store_true")
    args = cli.parse_args()
    if (args.mock and (args.model or args.ple)) or (not args.mock and not (args.model and args.ple)):
        cli.error("supply MODEL PLE for the real engine, or --mock alone for the test fixture")
    if not 1 <= args.steps <= 256 or args.trials < 1 or args.gpu < 0:
        cli.error("expected 1..256 steps, positive trials and non-negative GPU")
    names = list(MODES)
    binary = hashlib.sha256(args.engine.read_bytes()).hexdigest()
    for i in range(args.trials):
        trial = {}
        j = i % len(names)
        for mode in names[j:] + names[:j]:
            with tempfile.TemporaryDirectory() as folder:
                trial[mode] = replay(args, mode, folder)
        result = verify(trial, args.mock)
        print(json.dumps({"trial": i, "mock": args.mock, "binary_sha256": binary,
                          "steps": args.steps, "profiles": result}), flush=True)


if __name__ == "__main__":
    main()
