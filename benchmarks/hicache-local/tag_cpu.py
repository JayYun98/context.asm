#!/usr/bin/env python3
"""Time only the connector's SHA-256 input shape with a standard Python build."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import platform
import random
import ssl
import time


def verify(record):
    key, data = record
    tag = sha256(domain + key)
    tag.update(data)
    return tag.digest()


def run(items, workers):
    if workers == 1:
        return list(map(verify, items))
    tags = []
    for i in range(0, len(items), 128):
        with ThreadPoolExecutor(max_workers=workers) as executor:
            tags.extend(executor.map(verify, items[i:i + 128]))
    return tags


domain = sha256(b"synthetic-page-cpu-comparison").digest()
if __name__ == "__main__":
    size = 896 * 1024
    rng = random.Random(42)
    records = [(rng.randbytes(32), rng.randbytes(size)) for _ in range(1024)]
    expected = run(records, 1)
    fingerprint = sha256(b"".join(expected)).hexdigest()
    machine = dict(isa=platform.machine(), python=platform.python_version(),
                   crypto=ssl.OPENSSL_VERSION, module=sha256.__module__,
                   cpus=sorted(os.sched_getaffinity(0)), page=size,
                   tag_list_sha256=fingerprint, pages=len(records))
    for trial in range(-1, 8):
        for threads in ((4, 1) if trial % 2 else (1, 4)):
            cpu = time.process_time_ns()
            begin = time.perf_counter_ns()
            result = run(records, threads)
            elapsed = (time.perf_counter_ns() - begin) / 1e6
            used = (time.process_time_ns() - cpu) / 1e6
            if result != expected:
                raise ValueError("tag mismatch")
            print(json.dumps(dict(machine, trial=trial, workers=threads,
                                  wall_ms=elapsed, cpu_ms=used)), flush=True)
