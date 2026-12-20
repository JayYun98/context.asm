"""Verify the 4090 receipt. Each request has only three measured intervals."""
import json
from pathlib import Path
import re
from statistics import median
import sys


def check(valid, message):
    if not valid:
        raise ValueError(message)


def verify(doc):
    check("CUDA tiering OK" in doc["cuda.log"] and "ds4_store_test: ALL OK" in doc["unit.log"], "CUDA or CPU tests")
    check(any("RTX 4090" in line for line in doc["cuda.log"]), "missing device")
    check(doc["status"] == ["PASS"], "runner failure")
    check("4053/4053" in doc["prime.log"][-1], "incomplete prime")
    for arm, count in (("live", 1), ("offline", 8), ("capture", 1), ("restore", 1)):
        ready, *events = doc[arm + ".out"]
        check(ready == "READY 4096 stop" and len(events) == count * 5, "short output")
        timings = []
        log = doc[arm + ".log"]
        stats = [line for line in log if line.startswith("tier ")]
        check(len(stats) == count and all(" failed=0 " in s and " skipped=0 " in s for s in stats), "expert failures")
        ranges, = [line for line in log if line.startswith("ranges:")]
        costs = {key: int(v) for key, v in re.findall(r"([a-z_]+)=(\d+)", ranges)}
        check(costs["verified_local"] > 0 and (0 < costs["http_requested"] <= 3_000_000_000
              if arm == "live" else costs["http_requested"] == 0), "unexpected HTTP usage")
        for i in range(0, len(events), 5):
            check(events[i:i + 4] == ["T 20", "T 201", "T 20", "T 13"], f"{arm} token mismatch")
            fields = events[i + 4].split()
            check(fields[:3] == ["DONE", "4", "5"] and fields[5] == "length", "invalid event")
            check(int(fields[8]) == (4 if arm == "restore" else 0), "incorrect prefix reuse")
            timings.append((float(fields[3]), 3000 / float(fields[4])))
        first, rate = zip(*(timings[1:] or timings))
        print(f"{arm}: {count*4} matching IDs; {ranges}; "
              f"TTFT {median(first):.2f} ms; {median(rate):.3f} tok/s ({min(rate):.3f}–{max(rate):.3f})")

    check(any("restore tier=" in line and "tokens=4" in line for line in doc["restore.log"]), "missing disk hit")
    check(any("saved tokens=4" in line for line in doc["capture.log"]), "missing disk write")


if __name__ == "__main__":
    verify(json.loads(Path(sys.argv[1]).read_text()))
