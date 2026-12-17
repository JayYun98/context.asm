"""Use the native cache with five token IDs and a small stand-in for model state."""
import ctypes as C
import hashlib
import os
import tempfile
from contextlib import contextmanager

lib = C.CDLL("./build/libcontext.so")
ptr, u64 = C.c_void_p, C.c_uint64


class Result(C.Structure):
    _fields_ = [("tokens", u64), ("bytes", u64)]


def bind(name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = args, result
    return fn


create = bind("cc_create", ptr, u64, u64, ptr)
attach = bind("cc_bind", u64, ptr, u64, u64)
put = bind("cc_put", u64, ptr, ptr, u64, ptr, u64)
status = bind("cc_status", C.c_int64, ptr)
match = bind("cc_match", Result, ptr, ptr, u64, ptr, u64)
tier = bind("cc_tier", u64, ptr)
destroy = bind("cc_destroy", C.c_int64, ptr)

DOMAIN = hashlib.sha256(b"context.asm example: synthetic state v1").digest()
PREFIX = (11, 22, 33, 44)
STATE = b"example state after four tokens"


def ids(tokens):
    return (C.c_uint32 * len(tokens))(*tokens)


@contextmanager
def open_cache(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        cache = create(2, 4096, DOMAIN)
        if not cache:
            raise MemoryError("cc_create failed")
        try:
            if not attach(cache, fd, 2):
                raise RuntimeError("cc_bind failed")
            yield cache
        finally:
            destroy(cache)
    finally:
        os.close(fd)


def lookup(cache, label, tokens):
    out = C.create_string_buffer(len(STATE))
    hit = match(cache, ids(tokens), len(tokens), out, len(out))
    if hit.tokens and out.raw[:hit.bytes] != STATE:
        raise RuntimeError("Unexpected checkpoint contents")
    source = ("miss", "RAM", "file")[tier(cache)]
    text = " ".join(map(str, tokens))
    print(f"{label:<16}{text:<17}{source:<8}{hit.tokens:>6}{len(tokens)-hit.tokens:>6}")


def main():
    print("Request         Token IDs        Source  Reused  Left")
    with tempfile.TemporaryDirectory() as directory:
        with open_cache(directory) as cache:
            lookup(cache, "First request", PREFIX + (55,))
            if not put(cache, ids(PREFIX), len(PREFIX), STATE, len(STATE)):
                raise RuntimeError("cc_put failed")
            error = status(cache)
            if error < 0:
                raise OSError(-error, os.strerror(-error))
            lookup(cache, "New suffix", PREFIX + (66,))

        # The new cache has no RAM entries. Only the saved file survives.
        with open_cache(directory) as cache:
            lookup(cache, "Fresh cache", PREFIX + (66,))
            lookup(cache, "Changed prefix", (11, 22, 33, 99, 66))


if __name__ == "__main__":
    main()
