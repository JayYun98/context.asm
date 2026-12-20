"""Verify the saved runs without loading a model. Also accepts new --report files."""
import json
from pathlib import Path
from statistics import median
import sys


def summarize(path):
    data = json.loads(path.read_text())
    schedule = "A" + "BAA" * 5
    off, on, restart = data["off"], data["on"], data["restart"]
    if (data["schedule"], len(off), len(on), len(restart), data["steps"]) != (schedule, 16, 16, 5, 64):
        raise ValueError(f"{path}: expected one warmup, five BAA cycles and five restarts")
    reference = {"A": off[0], "B": off[1]}
    states = {"A": on[0]["saved_bytes"], "B": on[1]["saved_bytes"]}
    if min(states.values()) <= 0:
        raise ValueError("seed did not store state")
    compared = 0
    for group, runs in [("off", off), ("on", on), ("restart", restart)]:
        for i, row in enumerate(runs):
            tag = "A" if group == "restart" else schedule[i]
            expected = reference[tag]
            if group == "off":
                tier = "off"
            elif group == "restart":
                tier = "file"
            elif i < 2:
                tier = "cold"
            else:
                tier = "ram" if i % 3 == 0 else "file"
            n = expected["prompt_tokens"]
            hit = tier in ("file", "ram")
            actual = tuple(row[k] for k in ("source", "prompt_tokens", "reused", "prefill_tokens",
                                            "restored_bytes", "disk_status"))
            if actual != (tier, n, n - 1 if hit else 0, 1 if hit else n, states[tag] if hit else 0, 0):
                raise ValueError(f"{path} {group}[{i}]: inconsistent checkpoint {actual}")
            if (len(row["ids"]) != 64 or row["ids"] != expected["ids"] or
                    row["text"] != expected["text"] or row["ttft_us"] <= 0):
                raise ValueError(f"{path} {group}[{i}]: output or timing mismatch")
            if hit:
                compared += len(row["ids"])

    print(f"{path.name}: {compared} restored IDs matched, {states['A']} bytes for A")
    for label, runs in [("off", off[2::3]), ("file", on[2::3]), ("ram", on[3::3]),
                        ("restart", restart)]:
        times = [row["ttft_us"] / 1000 for row in runs]
        print(f"  {label:7} {median(times):8.3f} ms  [{min(times):.3f}, {max(times):.3f}]")


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[2] / "build/recorded/cpu-v1"
    for name in sys.argv[1:] or [here / "stories.json", here / "mamba.json"]:
        summarize(Path(name))
