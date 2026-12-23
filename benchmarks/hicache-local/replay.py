#!/usr/bin/env python3
"""Paired, serial storage replay. One long-lived interpreter per build."""
import argparse
from contextlib import contextmanager, ExitStack
import cProfile
import ctypes
import hashlib
import io
import json
import os
from pathlib import Path
import pstats
import random
import resource
import socket
import subprocess
import sys
import tempfile
import time

REFERENCES = ("file", "nixl", "mooncake")


def build_hash(root):
    fingerprint = hashlib.sha256()
    for name in ("build/libcontext-paged.so.1", "bindings/python/context_asm/__init__.py",
                 "bindings/python/context_asm/_native.py",
                 "connectors/context_asm_connectors/_store.py",
                 "connectors/context_asm_connectors/sglang.py"):
        fingerprint.update(hashlib.sha256((root / name).read_bytes()).digest())
    return fingerprint.hexdigest()


@contextmanager
def local_master(executable):
    """Start a dedicated local master; never attach to an existing store."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = sock.getsockname()
    master = subprocess.Popen([executable, "--rpc_address=127.0.0.1",
                               f"--rpc_port={address[1]}", "--enable_metric_reporting=false"],
                              stdout=sys.stderr)
    try:
        for _ in range(100):
            check(master.poll() is None, "Mooncake master failed")
            try:
                with socket.create_connection(address, timeout=.1):
                    break
            except OSError:
                time.sleep(.1)
        else:
            raise RuntimeError("Mooncake master timed out")
        yield f"127.0.0.1:{address[1]}"
    finally:
        master.terminate()
        try:
            master.wait(timeout=5)
        except subprocess.TimeoutExpired:
            master.kill()
            master.wait()


def prompt(n, trial):
    rng = random.Random(f"42/{n}/{trial}")
    ids = [rng.randrange(1000, 20000) for _ in range(n + 1)]
    ids[-12:] = [16, 17, 18, 19] * 3
    return ids[:n]


def check(value, message):
    if not value:
        raise RuntimeError(message)


def profile_op(store, fn):
    with store.open() as db:
        before = db.metrics()["checkpoints"]
    from context_asm import Cache, _native
    try:
        counters = ((ctypes.c_uint64 * 3) * 520).in_dll(_native.library(), "hicache_trace")
    except ValueError:
        counters = None
    generation = 0
    if before:
        with Cache.inspect(store.path) as reader:
            generation = reader.generation
    counts = dict(opens=0, read_bytes=0, written_bytes=0, requests=0, rejected=0,
                  evictions=0, captures=0, references=0)
    original = store.open
    tag = getattr(store, "_tag", None)
    hash_work = []

    def measured_tag(key, data):
        # cProfile is attached to the owner thread. Collect task CPU separately
        # to avoid counting the time that hash workers spend waiting to run.
        start = time.thread_time_ns()
        result = tag(key, data)
        hash_work.append((len(data), time.thread_time_ns() - start))
        return result

    @contextmanager
    def measured():
        with original() as db:
            yield db
            stats = db.metrics()
            for k in counts:
                counts[k] += 1 if k == "opens" else stats[k]

    def proc_io():
        return {k: int(v) for k, v in (line.split(":") for line in
                Path("/proc/self/io").read_text().splitlines())}

    store.open = measured
    if tag is not None:
        store._tag = measured_tag
    try:
        start = proc_io()
        profiler = cProfile.Profile()
        if counters is not None:
            ctypes.memset(ctypes.addressof(counters), 0, ctypes.sizeof(counters))
        value = profiler.runcall(fn)
        if counters is not None:
            names = {3: "close", 9: "mmap", 11: "munmap", 17: "pread", 18: "pwrite",
                     28: "madvise", 73: "flock", 74: "fsync", 75: "fdatasync",
                     257: "openat", 263: "unlinkat", 264: "renameat", 285: "fallocate",
                     512: "hash", 513: "copy", 514: "equal"}
            counts["native"] = {names.get(i, str(i)): list(sample)
                                for i, sample in enumerate(counters) if sample[0]}
        end = proc_io()
    finally:
        store.open = original
        if tag is not None:
            store._tag = tag
    if tag is not None:
        counts["tag_calls"] = len(hash_work)
        counts["tag_payload_bytes"] = sum(size for size, _ in hash_work)
        counts["tag_cpu_ns"] = sum(ns for _, ns in hash_work)
    counts.update({k: end[k] - start[k] for k in ("rchar", "wchar", "syscr", "syscw")})
    with store.open() as db:
        counts["checkpoints"] = db.metrics()["checkpoints"]
    if counts["checkpoints"]:
        with Cache.inspect(store.path) as reader:
            counts["commits"] = reader.generation - generation
    out = io.StringIO()
    pstats.Stats(profiler, stream=out).strip_dirs().sort_stats("tottime").print_stats(14)
    counts["profile"] = out.getvalue()
    return value, counts


def setup(args, directory):
    import torch
    import sg_cpu
    api, factory, Pool, Save, Get, Control = sg_cpu.load(args.sg)
    torch.set_num_threads(args.threads)
    pool = Pool()
    pool.layout, pool.page_size = "page_first", 16
    pool.layer_num, pool.start_layer, pool.end_layer = 28, 0, 28
    pool.head_num, pool.head_dim = 4, 128
    pool.dtype, pool.device, pool.pin_memory = torch.bfloat16, "cpu", False
    options = dict(path=directory, model_digest=hashlib.sha256(b"synthetic").hexdigest(),
                   domain="qwen25-bf16", slots=args.slots, storage_bytes=2**32,
                   backend_name="context_asm", interface_v1=True,
                   class_name="ContextAsmStorage", module_path="context_asm_connectors.sglang")
    for override in args.hash_workers:
        label, value = override.split("=")
        if label == args.worker:
            options["hash_workers"] = int(value)
    for override in args.group_pages:
        label, value = override.split("=")
        if label == args.worker:
            options["batch_pages"] = int(value)
    cfg = api.HiCacheStorageConfig(0, 1, False, True, "/root/kv/model", options)
    ctrl = Control()
    ctrl.page_size, ctrl.storage_batch_size = 16, 128
    ctrl.mem_pool_host, ctrl.get_hash_str = pool, api.get_hash_str
    if args.worker == "file":
        os.environ["SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"] = directory
        ctrl.storage_backend = api.HiCacheFile(cfg)
        ctrl.page_set_func, ctrl.page_get_func = ctrl._generic_page_set, ctrl._generic_page_get
    elif args.worker == "nixl":
        from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
        os.environ["SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR"] = directory
        ctrl.storage_backend = HiCacheNixl(cfg, plugin="POSIX")
        ctrl.page_set_func, ctrl.page_get_func = ctrl._generic_page_set, ctrl._generic_page_get
    elif args.worker == "mooncake":
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
        cfg.extra_config = dict(local_hostname="127.0.0.1", protocol="tcp", check_server=False,
                                master_server_address=os.environ["REPLAY_MASTER"],
                                metadata_server="P2PHANDSHAKE", global_segment_size="12gb",
                                device_name="")
        pool.size = max(args.lengths)
        pool.kv_buffer = torch.empty((2, pool.size, 28, 4, 128), dtype=pool.dtype)
        ctrl.storage_backend = MooncakeStore(cfg)
        ctrl.page_set_func, ctrl.page_get_func = ctrl._page_set_zero_copy, ctrl._page_get_zero_copy
    else:
        ctrl.storage_backend = factory.create_backend("dynamic", cfg, pool)
        ctrl.page_set_func, ctrl.page_get_func = ctrl._page_set_zero_copy, ctrl._page_get_zero_copy
    ctrl.storage_backend.register_mem_pool_host(pool)
    return ctrl, Save, Get


def trial(args, state, n, index):
    import numpy as np
    import torch
    ctrl, Save, Get = state
    pool = ctrl.mem_pool_host
    t = prompt(n, index)
    shape = (2, n, pool.layer_num, pool.head_num, pool.head_dim)
    size = 2 * 2 * n * pool.layer_num * pool.head_num * pool.head_dim
    common = n * args.reuse // 100 if index >= 0 else 0
    if common:
        t[:common] = prompt(n, -1)[:common]
    raw = np.random.PCG64([42, n, 0 if common == n else index + 1]).random_raw(size // 8)
    if 0 < common < n:
        # K and V live in separate halves. Replay the warmup prefix in both
        # without retaining the entire warmup or changing the workload seed.
        warmup = np.random.PCG64([42, n, 0])
        half = raw.size // 2
        shared = half * common // n
        for offset in (0, half):
            raw[offset:offset + shared] = warmup.random_raw(shared)
            warmup.advance(half - shared)
    expected = torch.from_numpy(raw.view(np.uint8)).view(torch.bfloat16).reshape(shape)
    if args.worker == "mooncake":
        pool.kv_buffer[:, :n].copy_(expected)
    else:
        pool.size = n
        pool.kv_buffer = expected.clone()
    indices = torch.arange(n, dtype=torch.int64)
    op = Get(str(index), indices, t)
    row = dict(build=args.worker, tokens=n, trial=index, kv_bytes=size, slots=args.slots,
               pages=n // 16, torch=torch.__version__, threads=torch.get_num_threads(),
               numpy=np.__version__, cpus=len(os.sched_getaffinity(0)), shared_tokens=common)
    if args.worker not in REFERENCES:
        row["build_sha256"] = os.environ["REPLAY_BUILD_HASH"]
        row["hash_workers"] = getattr(ctrl.storage_backend, "hash_workers", 1)
        row["group_limit"] = getattr(ctrl.storage_backend, "batch_pages", 1)

    def run(name, fn):
        if args.profile:
            result, diagnostics = profile_op(ctrl.storage_backend.store, fn)
            row[name + "_stats"] = diagnostics
            return result
        cpu_start = time.process_time_ns()
        start = time.perf_counter_ns()
        result = fn()
        row[name + "_ms"] = (time.perf_counter_ns() - start) / 1e6
        row[name + "_cpu_ms"] = (time.process_time_ns() - cpu_start) / 1e6
        return result

    initial = run("cold", lambda: ctrl._storage_hit_query(op))
    keys = []
    for i in range(0, n, 16):
        keys.append(ctrl.get_hash_str(t[i:i+16], keys[-1] if keys else None))
    check(initial == (keys[:common // 16], common), "unexpected prefix before save")
    backup = Save(indices, t, hash_value=keys)
    run("save", lambda: ctrl._page_backup(backup))
    check(backup.completed_tokens == n, "partial save")
    if args.profile and common:
        expected_write = (n - common) // 16 * (16 * size // n + 32)
        check(row["save_stats"]["written_bytes"] == expected_write, "unexpected shared KV bytes")
    pool.kv_buffer[:, :n].zero_()
    op.hash_value, count = run("probe", lambda: ctrl._storage_hit_query(op))
    check(count == n and op.hash_value == keys, f"incomplete probe {count}/{n}")
    run("fetch", lambda: ctrl._page_transfer(op))
    check(op.completed_tokens == n and not op.is_terminated(), "short fetch")
    check(torch.equal(pool.kv_buffer[:, :n].view(torch.uint8), expected.view(torch.uint8)),
          "restored KV bytes differ")
    if not args.profile:
        row["replay_ms"] = row["probe_ms"] + row["fetch_ms"]
        row["total_ms"] = row["save_ms"] + row["replay_ms"]
    row["maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row["verified_bytes"] = size
    row["finished_ns"] = time.time_ns()
    if args.worker != "mooncake":
        del pool.kv_buffer
    return row


def work(args):
    # Keep native diagnostics out of the JSON protocol.
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    if args.empty_store:
        print("ready", file=wire)
        for line in sys.stdin:
            with tempfile.TemporaryDirectory(dir=args.tmp) as path:
                row = trial(args, setup(args, path), *json.loads(line))
            print(json.dumps(dict(row, empty_store=True)), file=wire)
        return
    with tempfile.TemporaryDirectory(dir=args.tmp) as path:
        state = setup(args, path)
        print("ready", file=wire)
        for line in sys.stdin:
            row = trial(args, state, *json.loads(line))
            print(json.dumps(row), file=wire)
            if args.worker == "file":
                check(state[0].storage_backend.clear(), "file cleanup failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sg", required=True, help="sglang/ directory in the 0.5.6 wheel")
    ap.add_argument("--tmp", required=True, help="scratch root on the measured filesystem")
    ap.add_argument("--build", action="append", help="name=/absolute/repo or file, nixl, mooncake")
    ap.add_argument("--mooncake-master", default="mooncake_master")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    ap.add_argument("--slots", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--hash-workers", action="append", default=[], help="name=threads")
    ap.add_argument("--group-pages", action="append", default=[], help="name=page_cap")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--reuse", type=int, choices=(0, 50, 100), default=0,
                    help="repeat this percentage of the warmup prefix in full backups")
    ap.add_argument("--start", type=int, default=0, help="first measured seed index")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--empty-store", action="store_true",
                    help="initialize a private store before each File or context.asm trial")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if any("=" in b and b.partition("=")[0] in REFERENCES for b in args.build or ()):
        ap.error("file, nixl and mooncake are reserved names and take no build directory")
    if args.empty_store and (args.reuse or any(b in ("nixl", "mooncake") for b in args.build or ())):
        ap.error("empty stores require File or context.asm and no prefix reuse")
    if args.worker:
        return work(args)
    if args.reuse and (any(n * args.reuse % 1600 for n in args.lengths)
                       or any(b in REFERENCES for b in args.build or ())):
        ap.error("reuse requires whole shared pages and persistent context.asm builds")
    if not args.build or args.trials < 1 or args.start < 0 or not all(
            0 < n <= 16 * args.slots and n % 16 == 0 for n in args.lengths):
        ap.error("provide a build and lengths divisible by 16 fitting in the store")
    with ExitStack() as stack:
        run_builds(args, stack)


def run_builds(args, stack):
    workers = {}
    try:
        for build in args.build:
            env = dict(os.environ)
            name, _, root = build.partition("=")
            if name in REFERENCES:
                check(not args.profile, "native profiling requires context.asm")
                if name == "mooncake":
                    env["REPLAY_MASTER"] = stack.enter_context(local_master(args.mooncake_master))
            else:
                check(root, "context.asm builds require name=/path")
                root = Path(root).resolve()
                env["REPLAY_BUILD_HASH"] = build_hash(root)
                env["PYTHONPATH"] = os.pathsep.join(
                    [str(root/"connectors"), str(root/"bindings/python"), env.get("PYTHONPATH", "")])
                env["CONTEXT_ASM_LIB"] = str(root/"build/libcontext-paged.so.1")
            check(name and name not in workers, "build names must be unique")
            p = subprocess.Popen([sys.executable, *sys.argv, "--worker", name],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 env=env, text=True)
            workers[name] = p
            check(p.stdout.readline().strip() == "ready", f"{name} setup failed")
        for n in args.lengths:
            for i in [-1, *range(args.start, args.start + args.trials)]:
                order = list(workers)
                if i % 2:
                    order.reverse()
                for name in order:
                    p = workers[name]
                    print(json.dumps([n, i]), file=p.stdin, flush=True)
                    data = p.stdout.readline()
                    check(data, f"{name} failed at {n}/{i}")
                    print(data, end="", flush=True)
    finally:
        for p in workers.values():
            p.stdin.close()
        for p in workers.values():
            p.wait()
    check(all(p.returncode == 0 for p in workers.values()), "worker exit failure")


if __name__ == "__main__":
    main()
