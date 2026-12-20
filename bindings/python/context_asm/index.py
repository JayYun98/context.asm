"""Leased, replicated prefix directory for small trusted inference clusters."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import re
import socket
import socketserver
import struct
import time

from . import Cache, Config, MAX_TOKENS, _ids


# One domain per replica. The directory never supplies a network address.
MAX_OWNERS = 32
MAX_KEYS = 1024
MAX_FRAME = 3 << 20


def _send(sock, obj):
    data = json.dumps(obj, separators=(",", ":")).encode("ascii")
    if len(data) > MAX_FRAME:
        raise ValueError("oversize directory frame")
    sock.sendall(struct.pack("!I", len(data)) + data)


def _read(sock, n, deadline):
    data = bytearray()
    while len(data) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        sock.settimeout(remaining)
        chunk = sock.recv(n - len(data))
        if not chunk:
            raise EOFError
        data.extend(chunk)
    return data


def _recv(sock):
    timeout = sock.gettimeout()
    deadline = time.monotonic() + timeout
    try:
        n, = struct.unpack("!I", _read(sock, 4, deadline))
        if not 0 < n <= MAX_FRAME:
            raise ValueError("invalid directory frame")
        return json.loads(_read(sock, n, deadline))
    finally:
        sock.settimeout(timeout)


def _owners(names):
    if isinstance(names, (str, bytes)):
        raise ValueError('expected a collection of peer identifiers')
    names = frozenset(names)
    if not 1 <= len(names) <= MAX_OWNERS or not all(
            re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", name) for name in names):
        raise ValueError("expected 1..32 peer identifiers")
    return names


def _domain(value):
    if not isinstance(value, bytes) or len(value) != 32:
        raise ValueError("expected a 32-byte cache domain")
    return value


def _length(n):
    return type(n) is int and 0 < n <= MAX_TOKENS


def _keys(rows, limit):
    if not isinstance(rows, list) or len(rows) > limit:
        raise ValueError("invalid directory entry count")
    result = set()
    for n, key in rows:
        if not _length(n) or not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("invalid prefix key")
        result.add((n, key))
    return result


@dataclass(frozen=True, order=True)
class Location:
    tokens: int
    owner: str


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(self.server.timeout_seconds)
        try:
            self.server.exchange(self.request)
        except (OSError, ValueError, EOFError, TypeError, KeyError, RecursionError):
            # Reject an incomplete request without changing the last publication.
            return


class Replica(socketserver.TCPServer):
    """Serial service. Run serve_forever in a separate process or thread."""
    allow_reuse_address = True

    def __init__(self, address, domain, owners, *, timeout=2, clock=time.monotonic):
        self.domain = _domain(domain)
        self.owners = _owners(owners)
        self.clock = clock
        self.leases = {}
        self.timeout_seconds = _timeout(timeout)
        super().__init__(address, _Handler)

    def exchange(self, sock):
        version, domain, op, args = _recv(sock)
        if version != "CTXIDX01" or domain != self.domain.hex():
            raise ValueError("wrong protocol or domain")
        if op == "replace":
            name, seconds, rows = args
            if name not in self.owners or type(seconds) is not int or not 1 <= seconds <= 300:
                raise ValueError("bad lease")
            keys = _keys(rows, MAX_KEYS)
            self.leases[name] = self.clock() + seconds, keys
            _send(sock, "ok")
        elif op == "find":
            if not _length(args):
                raise ValueError("invalid query")
            now = self.clock()
            self.leases = {k: v for k, v in self.leases.items() if v[0] > now}
            lengths = {n for _, keys in self.leases.values() for n, _ in keys if n <= args}
            _send(sock, sorted(lengths))
            query = _keys(_recv(sock), len(lengths))
            now = self.clock()
            _send(sock, [(n, name) for name, (until, keys) in self.leases.items()
                         if until > now for n, _ in keys & query])


def _timeout(seconds):
    if not math.isfinite(seconds) or not 0.001 <= seconds <= 300:
        raise ValueError("invalid timeout")
    return seconds


def _prefixes(domain, raw, lengths):
    digest = hashlib.sha256(domain)
    start = 0
    for n in lengths:
        digest.update(raw[start:n * 4])
        yield n, digest.hexdigest()
        start = n * 4


class Directory:
    """Each writer publishes a full snapshot to every reachable replica."""

    def __init__(self, domain, replicas, peers, *, timeout=2):
        self.domain = _domain(domain)
        self.replicas = tuple(dict.fromkeys(replicas))
        if not 1 <= len(self.replicas) <= 8:
            raise ValueError("expected 1..8 replicas")
        _owners(peers)
        self.peers = dict(peers)
        self.timeout = _timeout(timeout)

    def _fanout(self, op, args, read):
        def request(address):
            try:
                with socket.create_connection(address, timeout=self.timeout) as sock:
                    _send(sock, ["CTXIDX01", self.domain.hex(), op, args])
                    return read(sock)
            except (OSError, ValueError, TypeError, EOFError, RecursionError, KeyError, OverflowError):
                return None

        with ThreadPoolExecutor(max_workers=len(self.replicas)) as pool:
            return [r for r in pool.map(request, self.replicas) if r is not None]

    def publish(self, owner, cache, *, ttl=30):
        """Pass None to withdraw. Returns acknowledgments, including zero on outage."""
        if owner not in self.peers or type(ttl) is not int or not 1 <= ttl <= 300:
            raise ValueError("invalid publisher or lifetime")
        keys = []
        if cache is not None:
            if cache.domain != self.domain:
                raise ValueError("incompatible cache domain")
            for ids, _ in cache.entries():
                digest = hashlib.sha256(self.domain + bytes(_ids(ids))).hexdigest()
                keys.append((len(ids), digest))
        return self._fanout("replace", [owner, ttl, keys], _recv).count("ok")

    def locate(self, ids, *, exact=False):
        """Return unique candidates, longest first. Never publish raw IDs."""
        array = _ids(ids)
        raw = bytes(array)
        count = len(array)

        def lookup(sock):
            sizes = _recv(sock)
            if (not isinstance(sizes, list) or len(sizes) > MAX_KEYS * MAX_OWNERS or
                    not all(_length(n) and n <= count for n in sizes) or sizes != sorted(set(sizes))):
                raise ValueError("invalid lookup response")
            if exact:
                sizes = [count] if count in sizes else []
            _send(sock, list(_prefixes(self.domain, raw, sizes)))
            valid = set(sizes)
            matches = set()
            for n, peer in _recv(sock):
                if _length(n) and n in valid and peer in self.peers:
                    matches.add(Location(n, peer))
            return matches

        answers = self._fanout("find", count, lookup)
        return sorted(set().union(*answers), key=lambda m: (-m.tokens, m.owner))

    def fetch(self, cache, ids, *, exact=False, transfer=None):
        """Import one verified hit. A stale advertisement is only a routing hint."""
        if self.domain != cache.domain:
            raise ValueError("incompatible cache domain")
        ids = tuple(ids)
        candidates = self.locate(ids, exact=exact)
        if not candidates:
            return None
        # cc_fetch may legally return a shorter prefix after eviction. Do not
        # install it into the live store on a request requiring an exact key.
        limit = cache.config.record_limit
        scratch = Config(slots=1, record_limit=limit, page_bytes=4096,
                         ram_bytes=(limit + 4095) // 4096 * 4096, storage_bytes=0)
        receive = transfer or tcp_fetch
        with Cache(self.domain, config=scratch) as stage:
            for hit in candidates:
                key = ids[:hit.tokens]
                try:
                    if receive(stage, self.peers[hit.owner], key, self.timeout) != hit.tokens:
                        continue
                except OSError:
                    continue
                data = stage.export(key, exact=True)
                if data is None:
                    continue
                cache.import_record(data)
                return hit
        return None


def tcp_fetch(cache, address, key, timeout):
    with socket.create_connection(address, timeout=timeout) as sock:
        # Native read/write syscalls need a blocking fd and kernel timeouts.
        sock.setblocking(True)
        tv = struct.pack("ll", int(timeout), int(timeout * 1_000_000) % 1_000_000)
        for opt in (socket.SO_RCVTIMEO, socket.SO_SNDTIMEO):
            sock.setsockopt(socket.SOL_SOCKET, opt, tv)
        return cache.fetch(sock, key)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--domain", type=bytes.fromhex, required=True, help="32-byte domain in hex")
    parser.add_argument("--owner", action="append", required=True, help="allowed peer ID, repeatable")
    args = parser.parse_args()
    if len(args.domain) != 32 or not 1 <= args.port <= 65535:
        parser.error("require a 32-byte domain and port 1..65535")
    with Replica((args.bind, args.port), args.domain, args.owner) as replica:
        try:
            replica.serve_forever()
        except KeyboardInterrupt:
            pass
