"""Replay a completed suffix sweep, preserving the separation of timing and audit."""
from pathlib import Path
import argparse
import json
from statistics import median

from suffix import choose, compare, schedule


def replay(root):
    def read(case, name):
        return json.loads((root / f"{case:02d}-{name}.json").read_text())

    grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    serial, worker = read(1, "fill"), read(1, "overlap")
    compare(serial, worker)
    limit = choose(grid, serial["rows"][:-1], worker["rows"][:-1])
    print("selected", limit)
    names = ("prior", "fill", "overlap", "adaptive")
    trials = {}
    sample = {}
    for case, start, reps in [(1, 100, 3), (2, 200, 5), (3, 200, 3)]:
        expected = list(schedule(grid, start, reps))
        ref = read(case, "fill")
        checks = ("fill", "overlap") if case == 1 else names
        if case == 3:
            cold = read(3, "full")
            if any(r["hit"] for r in cold["rows"]):
                raise ValueError("unexpected cold hit")
            compare(cold, ref, True)
        for name in checks:
            data = read(case, name)
            compare(ref, data, case == 3)
            if any(len(r["pieces"]) != 2 or (case < 3 and r["ttft_us"] <= 0) for r in data["rows"]):
                raise ValueError("invalid token stream or duration")
            if name == "adaptive" and data["threshold"] != limit:
                raise ValueError("recalibrated on validation")
            rows = data["rows"]
            if ([(r["index"], r["suffix"]) for r in rows] != expected + [expected[-3]] or
                    [r["hit"] for r in rows] != [0] * len(expected) + [512] or
                    rows[-1]["pieces"] != rows[-4]["pieces"]):
                raise ValueError(("unexpected trace", name, case))
            if case == 2:
                trials[name] = rows[:-1]
                sample[name] = rows[:3 * len(grid)]
            if case == 3:
                if any(r["pieces"] != t["pieces"] or len(r["ids"]) != 2
                       for r, t in zip(rows, sample[name])):
                    raise ValueError("timed and audited generations differ")
                if len(data["records"]) != 8:
                    raise ValueError("missing checkpoint hashes")
                for r in rows[:-1]:
                    ov = r["overlap_ns"]
                    if name in ("overlap", "adaptive"):
                        cutoff = limit if name == "adaptive" else 1
                        if ov is None or (ov >= 0) != (r["suffix"] >= cutoff):
                            raise ValueError("wrong dispatch")
                    if any(r["host"][k]["calls"] != n for k, n in (("fsync", 2), ("fdatasync", 1))):
                        raise ValueError("missing sync")
    print("suffix", *names, "paired gain (us), wins")
    for n in grid:
        samples = [[r["ttft_us"] for r in trials[k] if r["suffix"] == n] for k in names]
        diff = [s - w for s, w in zip(samples[1], samples[2])]
        print(n, *map(median, samples), median(diff), sum(x > 0 for x in diff))
    for name in names:
        print(name, "total us", sum(r["ttft_us"] for r in trials[name]))
        rows = read(3, name)["rows"][:-1]
        for key in ("pwrite", "discard", "fdatasync", "fsync", "copy", "hash"):
            print(key, *(sum(r["host"][key][k] for r in rows) for k in ("calls", "bytes", "ns")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    replay(parser.parse_args().out)
