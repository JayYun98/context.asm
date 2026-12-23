#!/usr/bin/env python3
"""Exercise on-disk compatibility using two real libraries in separate processes."""
import argparse
import errno
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from replay import check, setup


def worker(args):
    import numpy as np
    import torch
    from context_asm import Cache

    args.worker, args.hash_workers, args.threads, args.slots = "test", [], 2, 4
    args.group_pages = ["test=" + str(args.group)]
    ctrl, _, _ = setup(args, args.store)
    db, pool = ctrl.storage_backend, ctrl.mem_pool_host
    pool.size = 64
    buf = np.random.PCG64(42 + args.epoch).random_raw(64 * 57344 // 8)
    data = torch.from_numpy(buf.view(np.uint8)).view(torch.bfloat16).reshape(2, 64, 28, 4, 128)
    keys = [sha256(bytes([args.epoch, i])).hexdigest() for i in range(4)]
    indices = torch.arange(64)
    if args.action == "write":
        pool.kv_buffer = data
        check(all(db.batch_set_v1(keys, indices)), "incomplete save")
    elif args.action == "repack":
        cfg = db.store.config
        dest = Path(args.repacked) / db.store.path.name
        subprocess.run([sys.executable, str(Path(args.new) / "tools" / "ctx"), "migrate",
                        str(db.store.path), str(dest), "--to", "paged",
                        "--slots", str(cfg.slots), "--page-bytes", str(cfg.page_bytes),
                        "--record-limit", str(cfg.record_limit),
                        "--storage-bytes", str(cfg.storage_bytes)], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        pool.kv_buffer = torch.zeros_like(data)
        try:
            with Cache.inspect(db.store.path) as reader:
                gen = reader.generation
        except OSError as exc:
            if args.action == "downgrade" and exc.errno == errno.EBADMSG:
                print("old reader rejected extended extent IDs: EBADMSG")
                return
            raise
        check(all(db.batch_get_v1(keys, indices)), "incomplete fetch")
        check(torch.equal(data.view(torch.uint8), pool.kv_buffer.view(torch.uint8)),
              "wrong restored data")
        print(f"generation {gen}: all {data.nbytes} bytes match")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("sg", "tmp", "old", "new"):
        ap.add_argument("--" + key, required=True)
    ap.add_argument("--action", choices=["write", "read", "downgrade", "repack"])
    ap.add_argument("--store")
    ap.add_argument("--repacked")
    ap.add_argument("--group", type=int)
    ap.add_argument("--epoch", type=int)
    args = ap.parse_args()
    if args.action:
        return worker(args)

    def step(root, operation, epoch, source, target=None):
        print(Path(root).name, operation, epoch, flush=True)
        root = Path(root).resolve()
        env = dict(os.environ, CONTEXT_ASM_LIB=str(root / "build/libcontext-paged.so.1"),
                   PYTHONPATH=os.pathsep.join((str(root / "connectors"),
                                               str(root / "bindings/python"),
                                               os.environ.get("PYTHONPATH", ""))))
        args_ = [sys.executable, *sys.argv, "--action", operation, "--epoch", str(epoch),
                 "--store", source, "--group", str(group)]
        if target:
            args_.extend(("--repacked", target))
        subprocess.run(args_, env=env, check=True)

    for group in (1, 128):
        with TemporaryDirectory(dir=args.tmp) as store:
            print(f"batch_pages={group}", flush=True)
            step(args.old, "write", 0, store)
            step(args.new, "read", 0, store)
            step(args.new, "write", 1, store)
            step(args.old, "read" if group == 1 else "downgrade", 1, store)
            step(args.new, "read", 1, store)
            if group != 1:
                with TemporaryDirectory(dir=args.tmp) as repacked:
                    step(args.new, "repack", 1, store, repacked)
                    step(args.old, "read", 1, repacked)


if __name__ == "__main__":
    main()
