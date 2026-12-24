"""Compare QSA host staging on the same page store, optionally with one CUDA copy."""
import argparse
from contextlib import contextmanager
import ctypes as C
import hashlib
import json
from pathlib import Path
import struct
from time import monotonic_ns

P, U, I = C.c_void_p, C.c_uint64, C.c_int
PROFILE = (1 << 63) | (1 << 59) | (4096 << 41) | (512 << 24) | (1 << 16)
FIXED = 66158592
# Synthetic layout with the device audit's fixed bytes and per-token sizes.
LAYOUT = [(0, 1024)] * 20 + [(FIXED, 0)] + [(0, 256), (0, 64)] * 10
CUTS = (512, 2048, 2560, 3584)
LIMIT = 160 << 20


class Hit(C.Structure):
    _fields_ = [("tokens", U), ("size", U)]


class Region(C.Structure):
    _fields_ = [("device", U), ("fixed", U), ("stride", U)]


def fn(lib, name, result, *types):
    method = getattr(lib, name)
    method.argtypes, method.restype = types, result
    return method


def adapter(path):
    lib = C.CDLL(str(path.resolve()))
    return (fn(lib, "q4_region_match", Hit, P, P, U, P, U, I),
            fn(lib, "q4_region_put", U, P, P, U, P, U, U, P, U))


@contextmanager
def staging(cuda):
    if not cuda:
        buf = C.create_string_buffer(LIMIT)
        yield C.addressof(buf), None
        return

    driver = C.CDLL("libcuda.so.1")

    def call(name, *types):
        op = fn(driver, "cu" + name, I, *types)

        def checked(*args):
            err = op(*args)
            if err:
                raise RuntimeError(name, err)
        return checked

    ctx, host, dev, gpu = P(), P(), U(), I()
    call("Init", C.c_uint)(0)
    call("DeviceGet", P, I)(C.byref(gpu), 0)
    call("DevicePrimaryCtxRetain", P, I)(C.byref(ctx), gpu)
    try:
        call("CtxSetCurrent", P)(ctx)
        call("MemHostAlloc", P, U, C.c_uint)(C.byref(host), LIMIT, 0)
        call("MemAlloc_v2", P, U)(C.byref(dev), LIMIT)
        send = call("MemcpyHtoD_v2", U, P, U)
        read = call("MemcpyDtoH_v2", P, U, U)
        fill = call("MemsetD8_v2", U, C.c_ubyte, U)
        sync = call("CtxSynchronize")

        def transfer(out, size):
            fill(dev, 0x19, size)
            sync()
            start = monotonic_ns()
            send(dev, host, size)
            sync()
            elapsed = monotonic_ns() - start
            read(out, dev, size)
            return elapsed
        yield host.value, transfer
    finally:
        if dev.value:
            call("MemFree_v2", U)(dev)
        if host.value:
            call("MemFreeHost", P)(host)
        call("DevicePrimaryCtxRelease_v2", I)(gpu)


def payload(count):
    parts = [struct.pack("<QQQ", count, 0, PROFILE)]
    for index, (fixed, stride) in enumerate(LAYOUT):
        tag = bytes([index, count // 512 if fixed else 0])
        parts.append(hashlib.shake_128(tag).digest(fixed + stride * count))
    return b"".join(parts)


def measure(args):
    lib = C.CDLL(str(args.store.resolve()), mode=C.RTLD_GLOBAL)
    create = fn(lib, "cc_create_paged", P, P, P)
    destroy = fn(lib, "cc_destroy", C.c_int64, P)
    memcmp = fn(C.CDLL(None), "memcmp", I, P, P, U)
    before, after = adapter(args.before), adapter(args.after)
    plan = (Region * len(LAYOUT))(*(Region(i + 1, *size) for i, size in enumerate(LAYOUT)))
    cache = create((U * 6)(4, LIMIT, 65536, 4 * LIMIT, 0, 0), b"S" * 32)
    if not cache:
        raise MemoryError("page store")
    try:
        with staging(args.cuda) as (host, transfer):
            out = C.create_string_buffer(LIMIT) if transfer else host
            for count in CUTS:
                ids = (C.c_uint32 * count)(*range(count))
                if count == 512:
                    ids[0] = 512  # independent short request
                source = payload(count)
                size = len(source)
                prior = {2560: 2048, 3584: 2560}.get(count, 0)
                if prior and after[0](cache, ids, count, host, LIMIT, 0).tokens != prior:
                    raise ValueError("missing extension parent")
                kind = after[1](cache, ids, count, source, size, prior, plan, len(plan))
                if kind != (2 if prior else 1):
                    raise ValueError(("wrong save path", count, kind))
                for pair in range(args.pairs + 1):
                    for slot in (0, 1):
                        current = (pair + slot) % 2
                        match = (before, after)[current][0]
                        # Change the destination and device readback on each sample.
                        C.memset(host, 0xa5 ^ slot, size)
                        if transfer:
                            C.memset(out, 0x5a ^ slot, size)
                        start = monotonic_ns()
                        hit = match(cache, ids, count, host, LIMIT, 1)
                        stage = monotonic_ns() - start
                        if (hit.tokens, hit.size) != (count, size):
                            raise ValueError("incorrect hit")
                        to_device = transfer(out, size) if transfer else None
                        if memcmp(source, out, size):
                            raise ValueError(("incorrect bytes", pair, current, count))
                        if pair:
                            yield dict(cut=count, bytes=size, pair=pair, after=bool(current),
                                       stage_ns=stage, h2d_ns=to_device)
    finally:
        destroy(cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("store", "before", "after"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--cuda", action="store_true", help="use CUDA device 0")
    parser.add_argument("--pairs", type=int, default=10)
    args = parser.parse_args()
    if args.pairs < 1 or args.before.samefile(args.after):
        parser.error("pass two distinct adapters and a positive pair count")
    for row in measure(args):
        print(json.dumps(row), flush=True)
