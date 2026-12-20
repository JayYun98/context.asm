"""Verify complete ID arrays, restore counts and timings; report matched suffix windows."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import median


def require(check, message):
    if not check:
        raise ValueError(message)


def verify(row):
    n, cut = row["steps"], row["cut"]
    ref, left, right = row["control"], row["left"], row["right"]
    require(0 < cut <= n - 2, "empty suffix")
    for arm, begin, length in ((ref, 0, n), (left, 0, cut), (right, cut, n - cut)):
        times = arm["token_us"]
        require(arm["from"] == begin and len(times) == len(arm["ids"]) == length and not arm["interrupted"],
                "wrong start, short or interrupted arm")
        require(all(type(i) is int and i >= 0 for i in arm["ids"]), "invalid ID")
        require(times[0] == arm["first_us"] and times[-1] == arm["elapsed_us"]
                and all(a < b for a, b in zip(times, times[1:]))
                and times[-1] - times[0] == arm["decode_us"]
                and 0 < times[0] <= arm["first_wall_us"] <= arm["wall_us"], "invalid timing")
    require(ref["prompt_tokens"] == left["prompt_tokens"] == right["prompt_tokens"] > 0,
            "inconsistent prompt")
    require(not ref["restored"] and not left["restored"] and not ref["captures"]
            and right["restored"] == left["prompt_tokens"] + cut - 1 and right["restore_us"] > 0,
            "missing or unexpected restore")
    before, = left["captures"]
    after, = right["captures"]
    require(before["profile"] == after["profile"] and before["tokens"] == cut and after["tokens"] == n
            and before["sha256"] != after["sha256"], "missing durable boundary")
    split = left["ids"] + right["ids"]
    for i, (a, b) in enumerate(zip(ref["ids"], split)):
        require(a == b, f"ID mismatch at position {i}: {a} vs {b}")
    return ((n - cut - 1) * 1e6 / (ref["token_us"][-1] - ref["token_us"][cut]),
            (n - cut - 1) * 1e6 / right["decode_us"], right["first_us"] / 1000,
            right["first_wall_us"] / 1000, before["save_us"] / 1000, right["restore_us"] / 1000,
            ref["wall_us"] / 1000, (left["wall_us"] + right["wall_us"]) / 1000,
            after["written_bytes"] / after["bytes"] * 100)


def report(path, expected=None):
    groups = defaultdict(list)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as f:
        info = json.loads(next(f))
        for row in map(json.loads, f):
            key = row["model"], row["profile"]
            require(key[0] in info["models"] and key[1] in info["recipes"], "unknown arm")
            groups[key].append(row)
    require({k[0] for k in groups} == set(info["models"]), "missing model")
    if expected is not None:
        models, profiles, n, cut, rounds = expected
        require(set(groups) == {(m, p) for m in models for p in profiles}, "missing benchmark group")
        require(info["rounds"] == rounds and all((r["steps"], r["cut"]) == (n, cut)
                for g in groups.values() for r in g), "unexpected benchmark scope")
    print("| Model · profile | IDs (resumed) | Control tok/s | Resume tok/s | Worker first ms | Wall first ms | Save ms | Restore ms | Control ms | Split ms | Written % |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_ids = suffix = 0
    for (model, profile), group in groups.items():
        require([r["iteration"] for r in group] == list(range(info["rounds"])), "incomplete trials")
        require(len({(r["steps"], r["cut"], r["window"]) for r in group}) == 1, "different windows")
        values = list(zip(*(verify(row) for row in group)))
        count = sum(r["steps"] for r in group)
        remaining = sum(r["steps"] - r["cut"] for r in group)
        all_ids += count
        suffix += remaining
        cols = [f"{median(v):.2f}" + (f" ({min(v):.2f}–{max(v):.2f})" if len(v) > 1 and i < 2 else "")
                for i, v in enumerate(values)]
        print(f"| {model} · {profile} | {count} ({remaining}) | " + " | ".join(cols) + " |")
    print(f"\n{all_ids:,} matched, including {suffix:,} resumed.\n")
    return groups


def compare_writes(groups, path):
    with gzip.open(path, "rt") as f:
        next(f)
        previous = list(map(json.loads, f))
    require(len(previous) == sum(map(len, groups.values())), "missing fixed-offset reference")
    for row in previous:
        verify(row)
        current = groups[row["model"], row["profile"]][row["iteration"]]
        require(row["control"]["ids"] == current["control"]["ids"]
                and row["right"]["captures"][0]["sha256"] == current["right"]["captures"][0]["sha256"],
                "realignment changed state or IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="*")
    parser.add_argument("--recorded", action="store_true")
    args = parser.parse_args()
    if not args.recorded and not args.traces:
        parser.error("pass traces or --recorded")
    if args.recorded:
        folder = Path(__file__).resolve().parents[2] / "build/recorded/p29-p37/results"
        model_set = ("stories15M-q8_0.gguf", "mamba-130m-hf.F16.gguf", "Qwen3.5-0.8B-Q4_K_M.gguf")
        short = report(folder / "local.jsonl.gz", (model_set, ("greedy", "seeded"), 128, 53, 5))
        long = report(folder / "long.jsonl.gz", (model_set[:1], ("seeded",), 4096, 3217, 1))
        compare_writes(short, folder / "unaligned.jsonl.gz")
        compare_writes(long, folder / "long-unaligned.jsonl.gz")
        slot = json.loads((folder / "slot.json").read_text())
        require(slot["saved"] == slot["restored"]["tokens"] == slot["reused"] > 0
                and slot["split"] == slot["uninterrupted"] and len(slot["split"]) == 48, "slot mismatch")
    for path in args.traces:
        report(path)
