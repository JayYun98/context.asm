"""Paired v1 puts for the 1024-token Qwen4 FP16 payload. No model or GPU needed."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import struct
from time import monotonic_ns

N = 1024
SIZE = 87130112 + 24
LIMIT = SIZE + 80 + 4 * N
KEY = struct.pack("<1024I", *range(N))
P, U = c.c_void_p, c.c_uint64


class Result(c.Structure):
    _fields_ = [("tokens", U), ("size", U)]


def library(path):
    lib = c.CDLL(str(path.resolve()))
    for name, restype, args in (
            ("cc_create", P, [U, U, P]), ("cc_destroy", U, [P]),
            ("cc_put", U, [P, P, U, P, U]), ("cc_export", Result, [P, P, U, P, U])):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, restype
    return lib


def bench(lib, payload, out):
    cache = lib.cc_create(2, LIMIT, b"p" * 32)
    if not cache:
        raise MemoryError
    samples = []
    try:
        for i in range(4):
            payload[0] = i
            faults = getrusage(RUSAGE_SELF).ru_minflt
            start = monotonic_ns()
            accepted = lib.cc_put(cache, KEY, N, payload, SIZE)
            elapsed = monotonic_ns() - start
            samples.append([elapsed, getrusage(RUSAGE_SELF).ru_minflt - faults])
            if accepted != 1:
                raise RuntimeError("put failed")
        record = lib.cc_export(cache, KEY, N, out, LIMIT)
        if (record.tokens != N or record.size != LIMIT or
                memoryview(out).cast("B")[80:] != KEY + payload.raw):
            raise ValueError("unexpected record")
        return dict(puts_ns_faults=samples, sha256=hashlib.sha256(out).hexdigest())
    finally:
        lib.cc_destroy(cache)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("--trials", type=int, default=8)
    args = cli.parse_args()
    if args.trials < 2:
        cli.error("at least two paired trials are required")
    libs = {"before": library(args.before), "after": library(args.after)}
    data = c.create_string_buffer(SIZE)
    c.memset(data, 0x69, SIZE)
    dst = c.create_string_buffer(LIMIT)
    for trial in range(args.trials):
        order = list(libs)[::1 if trial % 2 == 0 else -1]
        rows = {name: bench(libs[name], data, dst) for name in order}
        if rows["before"]["sha256"] != rows["after"]["sha256"]:
            raise ValueError("record bytes differ")
        print(json.dumps(dict(trial=trial, **rows)), flush=True)
