#!/usr/bin/env python3
"""Check what SGLang admits when a probed page fails during restore."""
import argparse
import json
from pathlib import Path
from queue import Queue
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from replay import check, prompt, setup
from sg_cpu import methods


def run(args, store):
    ctrl, Save, Get = setup(args, store)
    # Run the upstream completion policy. Capture the handoff to the radix
    # tree instead of allocating a device pool or initializing TP.
    Radix, = methods(Path(args.sg) / "srt/mem_cache/hiradix_cache.py",
                     {"HiRadixCache": ("can_terminate_prefetch", "check_prefetch_progress")},
                     PrefetchOperation=Get, RadixKey=SimpleNamespace)
    radix = Radix()
    radix.tp_world_size, radix.prefetch_stop_policy = 1, "wait_complete"
    radix.cache_controller = ctrl
    radix.page_size, radix.enable_storage_metrics = ctrl.page_size, False
    ctrl.host_mem_release_queue = Queue()
    pages, unit = 132, ctrl.page_size
    n = pages * unit
    db, pool = ctrl.storage_backend, ctrl.mem_pool_host
    pool.size, pool.free = n, lambda indices: None
    raw = np.random.PCG64(42).random_raw(n * 57344 // 8)
    expected = torch.from_numpy(raw.view(np.uint8)).view(torch.bfloat16).reshape(2, n, 28, 4, 128)
    pool.kv_buffer = expected.clone()
    inputs, indices = prompt(n, 0), torch.arange(n)
    keys = []
    for i in range(0, n, unit):
        keys.append(ctrl.get_hash_str(inputs[i:i+unit], keys[-1] if keys else None))
    backup = Save(indices, inputs, hash_value=keys)
    ctrl._page_backup(backup)
    check(backup.completed_tokens == n, "save failed")

    def probe():
        op = Get("probe", indices, inputs)
        op.hash_value, count = ctrl._storage_hit_query(op)
        check(count == n and op.hash_value == keys, "short candidate prefix")
        pool.kv_buffer.zero_()
        return op

    def finish(op, count, mode):
        used = count * unit
        parent = SimpleNamespace(key=SimpleNamespace(extra_key=None), release_host=lambda: None)
        radix.ongoing_prefetch = {op.request_id: (parent, inputs, indices, op)}
        ctrl.prefetch_tokens_occupied = n
        admitted = []

        def insert(parent, key, restored, hashes):
            check(key.token_ids == inputs[:used], "admitted token IDs after miss")
            check(hashes == keys[:count], "admitted hashes after miss")
            check(torch.equal(restored, indices[:used]), "wrong admitted offsets")
            check(torch.equal(pool.kv_buffer[:, :used].view(torch.uint8),
                              expected[:, :used].view(torch.uint8)), "prior KV mismatch")
            admitted.append(used)
            return 0

        radix._insert_helper_host = insert
        check(not radix.can_terminate_prefetch(op), "completed before fetch")
        ctrl._page_transfer(op)
        check(op.completed_tokens == used, "counted unverified pages")
        check(op.is_terminated() == (count < pages), "wrong completion status")
        if count < pages:
            check(not pool.kv_buffer[:, used:used+unit].count_nonzero(), "bad page copied")
        check(radix.check_prefetch_progress(op.request_id), "stuck waiting for a failed read")
        check(admitted == [used] and not radix.ongoing_prefetch, "wrong radix handoff")
        check(ctrl.prefetch_tokens_occupied == 0, "token accounting leak")
        print(json.dumps(dict(case=mode, pages=pages, admitted=count, checked_bytes=used * 57344)))

    finish(probe(), pages, "complete")
    for pos in (0, 1, 127, 128, 129, pages - 1):
        key = struct.unpack("<8I", bytes.fromhex(keys[pos]))
        with db.store.open() as writer:
            original = writer.match(key, exact=True).payload
            writer.put(key, bytes([original[0] ^ 1]) + original[1:])
        finish(probe(), pos, "wrong_tag")
        with db.store.open() as writer:
            writer.put(key, original)
    op = probe()
    with db.store.open():
        finish(op, 0, "locked_after_probe")
    op = probe()
    db.clear()
    finish(op, 0, "clear_after_probe")
    check(ctrl._storage_hit_query(Get("cold", indices, inputs)) == ([], 0), "false hit after clear")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sg", required=True)
    ap.add_argument("--tmp", required=True)
    options = ap.parse_args()
    options.worker, options.threads, options.slots = "test", 2, 1024
    options.hash_workers, options.group_pages = [], []
    with TemporaryDirectory(dir=options.tmp) as path:
        run(options, path)
