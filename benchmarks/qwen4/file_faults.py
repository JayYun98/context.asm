"""Attribute the cost of a first spill reload vs a subsequent one (Linux)."""
from host_put import KEY, LIMIT, N, P, SIZE, U, Result, library
import ctypes as c
import os
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
import struct
import sys
import tempfile
from time import monotonic_ns


def reload_pair(path, payload, out):
    lib = library(path)
    for name, restype, args in (
            ("cc_bind", U, [P, U, U]), ("cc_tier", U, [P]),
            ("cc_status", c.c_int64, [P]), ("cc_match", Result, [P, P, U, P, U])):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, restype
    keys = [struct.pack("<I", i) + KEY[4:] for i in range(3)]
    with tempfile.TemporaryDirectory(dir=".") as d:
        fd = os.open(d, os.O_DIRECTORY | os.O_RDONLY)
        db = lib.cc_create(2, LIMIT, b"x" * 32)
        try:
            if not db or lib.cc_bind(db, fd, 8) != 1:
                raise RuntimeError("bind")
            for key in keys:
                if lib.cc_put(db, key, N, payload, SIZE) != 1 or lib.cc_status(db):
                    raise RuntimeError("put")
            for i, key in enumerate(keys[:2]):
                c.memset(out, 0, SIZE)
                faults = getrusage(RUSAGE_SELF).ru_minflt
                start = monotonic_ns()
                hit = lib.cc_match(db, key, N, out, SIZE)
                ns = monotonic_ns() - start
                count = getrusage(RUSAGE_SELF).ru_minflt - faults
                if hit.tokens != N or hit.size != SIZE or lib.cc_tier(db) != 2:
                    raise ValueError("wrong tier or extent")
                if memoryview(out).cast("B") != memoryview(payload).cast("B"):
                    raise ValueError("bad restore")
                print(path, i, ns, count, flush=True)
        finally:
            if db:
                lib.cc_destroy(db)
            os.close(fd)


if __name__ == "__main__":
    data = c.create_string_buffer(SIZE)
    c.memset(data, 0x69, SIZE)
    dst = c.create_string_buffer(SIZE)
    for name in sys.argv[1:]:
        reload_pair(Path(name), data, dst)
