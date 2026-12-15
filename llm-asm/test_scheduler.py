"""Use the unmodified sb_plan/sb_complete with two slots and a disk record."""
import ctypes as C
import os
import tempfile

lib = C.CDLL("./build/context-scheduler.so")
P, U, N, I = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int64


def api(name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


class Row(C.Structure):
    _fields_ = [("slot", U), ("kind", U), ("pos", U), ("count", U), ("version", N)]


class Binding(C.Structure):
    _fields_ = [("cache", P), ("ids", P), ("length", N)]


create = api("cc_create", P, N, N, P)
bind = api("cc_bind", I, P, N, N)
put = api("cc_put", I, P, P, N, P, N)
tier = api("cc_tier", I, P)
destroy = api("cc_destroy", I, P)
arena = api("sb_create", P, U, U, U, U, U)
admit = api("sb_admit", I, P, U, U, U)
release = api("sb_release", I, P, U)
plan = api("ctx_plan", I, P, P, U, U, U, P)
restore = api("ctx_complete", I, P, P, P, P, N)
complete = api("sb_complete", I, P, P, P, P)
kv = api("sb_kv", P, P, U, U)
length = api("sb_length", I, P, U)
free = api("sb_destroy", None, P)

if not __debug__:
    raise RuntimeError("run without -O")

with tempfile.TemporaryDirectory() as tmp:
    fd = os.open(tmp, os.O_DIRECTORY)
    domain = b"per-token-kv/v1".ljust(32, b"\0")
    cache = create(1, 4096, domain)
    a = arena(16, 2, 64, 4, 0)
    assert cache and a and bind(cache, fd, 8)
    prompt = (U * 32)(*range(32))
    payload = bytes(range(128))
    assert put(cache, prompt, 32, payload, 128)
    destroy(cache)
    cache = create(1, 4096, domain)
    assert cache and bind(cache, fd, 8)
    bindings = (Binding * 2)(Binding(cache, C.addressof(prompt), 32), Binding())
    rows = (Row * 2)()
    scratch = C.create_string_buffer(128)
    assert admit(a, 0, 32, 1) == admit(a, 1, 0, 1) == 0
    assert plan(a, rows, 2, 33, 32, bindings) == 2
    prefill, decode = rows
    assert (prefill.kind, decode.kind) == (1, 2)
    # Other work runs between the read-ahead request and payload consumption.
    assert restore(a, C.byref(decode), bindings, scratch, 128) == 0
    assert complete(a, C.byref(decode), prompt, b"live") == 0
    assert restore(a, C.byref(prefill), bindings, scratch, 127) == 0
    assert restore(a, C.byref(prefill), bindings, scratch, 128) == 1
    assert tier(cache) == 2 and length(a, 0) == 32
    assert b"".join(C.string_at(kv(a, 0, i), 4) for i in range(32)) == payload
    assert C.string_at(kv(a, 1, 0), 4) == b"live"
    assert release(a, 0) == admit(a, 0, 32, 0) == 0
    assert plan(a, rows, 2, 32, 32, bindings) == 1
    assert release(a, 0) == admit(a, 0, 32, 0) == 0
    assert restore(a, C.byref(rows[0]), bindings, scratch, 128) == -1
    assert length(a, 0) == 0
    assert plan(a, rows, 2, 16, 16, bindings) == 1
    assert restore(a, C.byref(rows[0]), bindings, scratch, 128) == 0
    free(a)
    destroy(cache)
    os.close(fd)
    print("scheduler OK: disk prefill, interleaved decode, cancellation, partial miss")
