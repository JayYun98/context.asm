#!/usr/bin/env python3
"""Compare full HiCache transfers with the same tag checks on preloaded bytes."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch

from replay import build_hash, check, prompt, setup, trial


def measure(args, n, directory):
    state = setup(args, directory)
    ctrl, _, Get = state
    storage = ctrl.storage_backend
    store, pool = storage.store, ctrl.mem_pool_host
    fixture = trial(args, state, n, 0)
    size = fixture["verified_bytes"]
    expected = torch.from_numpy(np.random.PCG64([42, n, 1]).random_raw(size // 8).view(np.uint8))
    pool.kv_buffer = torch.empty((2, n, 28, 4, 128), dtype=pool.dtype)
    indices, tokens = torch.arange(n), prompt(n, 0)
    keys, count = ctrl._storage_hit_query(Get("lookup", indices, tokens))
    check(count == n and len(keys) == n // ctrl.page_size, "incomplete prefix")
    with store.open() as cache:
        inputs = [(k, store.lookup(cache, k)) for k in map(bytes.fromhex, keys)]

    def checked_bytes():
        total = 0
        for start in range(0, len(inputs), ctrl.storage_batch_size):
            batch = inputs[start:start + ctrl.storage_batch_size]
            for page in storage._pipeline(store.verified, batch, len(batch)):
                check(page is not None, "bad tag on preloaded data")
                total += len(page)
        return total

    for i in range(-1, args.trials):
        row = dict(trial=i, tokens=n, build_sha256=fixture["build_sha256"], kv_bytes=size,
                   cpus=fixture["cpus"], hash_workers=fixture["hash_workers"])
        order = ["verify", "transfer"] if not i % 2 else ["transfer", "verify"]
        for name in order:
            if name == "transfer":
                pool.kv_buffer.zero_()
                op = Get(str(i), indices, tokens)
                op.hash_value = list(keys)
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            if name == "transfer":
                ctrl._page_transfer(op)
            else:
                verified = checked_bytes()
            row[name + "_ms"] = (time.perf_counter_ns() - start) / 1e6
            row[name + "_cpu_ms"] = (time.process_time_ns() - cpu) / 1e6
            if name == "transfer":
                check(op.completed_tokens == n and not op.is_terminated(), "short transfer")
                check(torch.equal(pool.kv_buffer.view(torch.uint8).flatten(), expected),
                      "restored KV bytes differ")
            else:
                check(verified == size, "short verification")
        row["verified_bytes"] = size
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sg", required=True)
    ap.add_argument("--tmp", required=True)
    ap.add_argument("--build", type=Path, default=Path.cwd())
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be positive")
    root = args.build.resolve()
    sys.path[:0] = [str(root / "bindings/python"), str(root / "connectors")]
    os.environ["CONTEXT_ASM_LIB"] = str(root / "build/libcontext-paged.so.1")
    os.environ["REPLAY_BUILD_HASH"] = build_hash(root)
    args.worker, args.slots, args.threads = "candidate", 1024, 2
    args.group_pages, args.hash_workers = [], []
    args.reuse, args.profile = 0, False
    for n in (4096, 16384):
        with TemporaryDirectory(dir=args.tmp) as directory:
            measure(args, n, directory)
