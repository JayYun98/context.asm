"""Optional rsocket transfer for a caller-supplied RDMA connection manager."""
import ctypes as C

from . import _native as N, _check, _ids
from .index import _timeout


class _Peer(C.Structure):
    _fields_ = [("cache", N.Ptr), ("domain", C.POINTER(C.c_ubyte)),
                ("record_limit", N.U64), ("timeout_ms", C.c_int)]


def _peer(cache, timeout):
    return _Peer(cache._handle(), N.Domain.from_buffer_copy(cache.domain),
                 cache.config.record_limit, int(_timeout(timeout) * 1000))


class Rdma:
    """open_stream(address, timeout) must yield a connected integer rsocket."""

    def __init__(self, library, open_stream):
        self.open_stream = open_stream
        self.lib = C.CDLL(str(library))
        self.lib.cc_rdma_fetch.argtypes = [C.POINTER(_Peer), C.c_int, N.Span, N.U64]
        self.lib.cc_rdma_fetch.restype = N.I64
        self.lib.cc_rdma_serve.argtypes = [C.POINTER(_Peer), C.c_int]
        self.lib.cc_rdma_serve.restype = N.I64

    def fetch(self, cache, address, ids, timeout):
        key = _ids(ids)
        peer = _peer(cache, timeout)
        with self.open_stream(address, timeout) as rs:
            return _check(self.lib.cc_rdma_fetch(C.byref(peer), rs, N.Span(key, len(key)), len(key)))

    def serve(self, cache, rs, timeout=2):
        peer = _peer(cache, timeout)
        return bool(_check(self.lib.cc_rdma_serve(C.byref(peer), rs)))
