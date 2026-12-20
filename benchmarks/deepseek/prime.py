"""Optionally warm a subset of the pinned 1214 trace, leaving the last layers on demand."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experimental/deepseek"))
from range_manifest import Manifest, EXPERT
from range_store import Store

PIN = "b5cfe7c024dbf3cf48407e4214f86a266ee09de5e22ccd1eeb80dbaeba5fbb89"
REV = "d84dcdef7b153330554f89c54070152486b12b8f"
BASE = "https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/{revision}/UD-Q2_K_XL"


def jobs(store, layers):
    for i, shard in enumerate(store.manifest.shards):
        blocks = sorted(map(int, shard.digests))
        for region in shard.regions:
            if region.kind == "expert" and int(EXPERT.fullmatch(region.tensor)[1]) >= layers:
                continue
            start = store.offsets[i, region]
            for idx in blocks:
                if start <= idx < start + region.count():
                    yield i, region, idx - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--layers", type=int, default=38)
    p.add_argument("--budget", type=int, default=30_000_000_000)
    args = p.parse_args()
    if not 0 <= args.layers <= 40 or args.budget < 0:
        p.error("invalid layers or budget")
    m = Manifest.load(HERE / "1214-replay.json", REV, PIN)
    with ExitStack() as stack:
        store = Store(stack, args.cache, m, PIN, BASE, 0, args.budget, resolve=True)

        def load(job):
            for attempt in range(3):
                try:
                    store.block(*job)
                    return
                except OSError as error:
                    if attempt == 2 or "fetch failed" not in str(error):
                        raise
                    time.sleep(2 ** attempt)

        selected = list(jobs(store, args.layers))
        with ThreadPoolExecutor(max_workers=8) as pool:
            for i, _ in enumerate(pool.map(load, selected), 1):
                if i % 200 == 0 or i == len(selected):
                    print(f"prime {i}/{len(selected)} http_requested={store.spent} verified_local={store.reused}", flush=True)


if __name__ == "__main__":
    main()
