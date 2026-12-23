"""ctypes declarations for Linux x86-64 context.asm, ABI 1."""
import ctypes as C
import functools
import os
from pathlib import Path
import sys

U64, I64, U32, Ptr = C.c_uint64, C.c_int64, C.c_uint32, C.c_void_p
Domain = C.c_ubyte * 32


class Options(C.Structure):
    _fields_ = [(name, U64) for name in
                "slots record_limit page_bytes ram_bytes storage_bytes io".split()]


class Catalog(C.Structure):
    _fields_ = [("options", Options), ("domain", Domain),
                ("generation", U64), ("entries", U64)]


class Span(C.Structure):
    _fields_ = [("ids", C.POINTER(U32)), ("count", U64)]


class Costs(C.Structure):
    _fields_ = [(name, U64) for name in ("ram", "device", "file", "token")]


class PrefixPlan(C.Structure):
    _fields_ = [(name, U64) for name in ("tokens", "restore", "total", "cold")]


class Region(C.Structure):
    _fields_ = [("op", U64), ("parent_offset", U64), ("parent_bytes", U64),
                ("data", C.c_char_p), ("bytes", U64)]


class PutItem(C.Structure):
    _fields_ = [("key", Span), ("data", C.c_char_p), ("bytes", U64)]


class Result(C.Structure):
    _fields_ = [("tokens", U64), ("bytes", U64)]


class Edit(C.Structure):
    _fields_ = [("offset", U64), ("bytes", U64), ("data", Ptr)]


class Metrics(C.Structure):
    _fields_ = [(name, I64 if name == "ring_error" else U64) for name in """
        checkpoints logical_bytes references unique_pages
        ram_bytes storage_bytes device_bytes ram_limit storage_limit device_limit
        requests misses ram_hits file_hits device_hits mixed_hits
        reused_tokens captures forks shared_pages evictions
        read_bytes written_bytes uploads downloads rejected
        ring_reads worker_reads discarded ring_error
        device_errors device_evictions uploaded_bytes downloaded_bytes
    """.split()]


@functools.lru_cache(maxsize=1)
def library():
    if sys.platform != "linux" or os.uname().machine != "x86_64":
        raise OSError("context.asm requires Linux x86-64")
    root = Path(__file__).resolve().parents[3]
    local = root / "build/libcontext-paged.so.1"
    path = os.environ.get("CONTEXT_ASM_LIB") or (str(local) if local.is_file()
                                                else "libcontext-paged.so.1")
    lib = C.CDLL(path)

    def bind(name, result, *args):
        fn = getattr(lib, "cc_" + name)
        fn.restype = result
        fn.argtypes = args
        return fn

    for version in ("abi_version", "record_version", "paged_abi_version"):
        if bind(version, U32)() != 1:
            raise RuntimeError(f"unsupported cc_{version}")
    bind("create", Ptr, U64, U64, Domain)
    bind("create_paged", Ptr, C.POINTER(Options), Domain)
    bind("open_catalog", I64, C.c_int, C.POINTER(Catalog), C.POINTER(Ptr))
    bind("destroy", I64, Ptr)
    bind("bind", U64, Ptr, U64, U64)
    bind("put", U64, Ptr, Ptr, U64, Ptr, U64)
    if hasattr(lib, "cc_put_many"):  # Older ABI 1 libraries only have cc_put.
        bind("put_many", I64, Ptr, C.POINTER(PutItem), U64)
    bind("borrow", Result, Ptr, Ptr, U64, C.POINTER(Ptr))
    bind("borrow_exact", Result, Ptr, Ptr, U64, C.POINTER(Ptr))
    bind("tier", U64, Ptr)
    if hasattr(lib, "cc_tier_plan_prefix"):
        bind("tier_set_costs", I64, Ptr, C.POINTER(Costs))
        bind("tier_plan_prefix", I64, Ptr, Span, U64, U64, C.POINTER(PrefixPlan))
    bind("status", I64, Ptr)
    if hasattr(lib, "cc_capture_regions"):
        bind("capture_regions", I64, Ptr, Span, Span, C.POINTER(Region), U64)
    bind("fork", I64, Ptr, Span, Span, U64, C.POINTER(Edit), U64)
    bind("metrics_read", I64, Ptr, C.POINTER(Metrics))
    bind("key_at", I64, Ptr, U64, C.POINTER(Span), C.POINTER(U64))
    if hasattr(lib, "cc_key_size"):
        bind("key_size", I64, Ptr, Span)
    bind("export", Result, Ptr, Ptr, U64, Ptr, U64)
    bind("import", U64, Ptr, Ptr, U64)
    bind("flush", I64, Ptr, Ptr, U64)
    bind("submit", U64, Ptr, Ptr, U64)
    bind("submit_exact", U64, Ptr, Ptr, U64)
    bind("complete", I64, Ptr, U64)
    bind("prefetch", U64, Ptr, Ptr, U64)
    bind("fetch", I64, Ptr, C.c_int, Ptr, U64)
    bind("serve", I64, Ptr, C.c_int)
    return lib
