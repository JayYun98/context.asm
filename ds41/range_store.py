"""One exclusive writer per manifest. Verified blocks are immutable until shutdown."""
from __future__ import annotations

import fcntl
import hashlib
import http.client
import os
import queue
import stat
import sys
import threading
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from range_manifest import EXPERT, Manifest


class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme != "https":
            raise OSError("non-HTTPS redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_range(response, size, off, n):
    end = off + n - 1
    h = response.headers
    if (response.status != 206 or h.get_all("Content-Range") != [f"bytes {off}-{end}/{size}"]
            or h.get_all("Content-Length") != [str(n)] or h.get("Transfer-Encoding")
            or h.get_all("Content-Encoding", ["identity"]) != ["identity"]):
        raise ValueError("expected exact unencoded 206 range")
    data = response.read(n + 1)
    if len(data) != n:
        raise ValueError("short HTTP body")
    return data


def download(url, size, off, n):
    end = off + n - 1
    req = urllib.request.Request(url, headers={"Range": f"bytes={off}-{end}", "Accept-Encoding": "identity"})
    try:
        with urllib.request.build_opener(Redirect).open(req, timeout=45) as response:
            return read_range(response, size, off, n)
    except (OSError, http.client.HTTPException) as exc:
        raise OSError(f"range fetch failed ({type(exc).__name__})") from None


class Resolved:
    """For origins that issue a shard-wide HTTPS redirect on HEAD."""
    def __init__(self, stack):
        self.lock = threading.Lock()
        self.links = {}
        self.pools = {}
        stack.callback(self.close)

    def close(self):
        for pool in self.pools.values():
            while not pool.empty():
                pool.get_nowait().close()

    def resolve(self, url):
        with self.lock:
            if url not in self.links:
                req = urllib.request.Request(url, method="HEAD")
                with urllib.request.build_opener(Redirect).open(req, timeout=30) as res:
                    u = urllib.parse.urlsplit(res.geturl())
                if u.scheme != "https" or not u.hostname or u.username is not None:
                    raise ValueError("expected HTTPS shard URL")
                self.links[url] = u
                self.pools.setdefault(u.netloc, queue.LifoQueue())
            u = self.links[url]
            return u, self.pools[u.netloc]

    def __call__(self, url, size, off, n):
        conn = None
        try:
            u, pool = self.resolve(url)
            try:
                conn = pool.get_nowait()
            except queue.Empty:
                conn = http.client.HTTPSConnection(u.hostname, u.port, timeout=45)
            target = urllib.parse.urlunsplit(("", "", u.path, u.query, ""))
            conn.request("GET", target, headers={"Range": f"bytes={off}-{off+n-1}", "Accept-Encoding": "identity"})
            with conn.getresponse() as res:
                data = read_range(res, size, off, n)
            pool.put(conn)
            conn = None
            return data
        except (OSError, http.client.HTTPException) as exc:
            raise OSError(f"range fetch failed ({type(exc).__name__})") from None
        finally:
            if conn is not None:
                conn.close()


def sync_write(fd, data, off):
    if os.pwrite(fd, data, off) != len(data):
        raise OSError("short range write")
    os.fsync(fd)


class Store:
    def __init__(self, stack: ExitStack, root, manifest: Manifest, pin, base, ahead, budget, resolve=False):
        self.manifest = manifest
        self.origin = None
        self.download = Resolved(stack) if resolve else download
        if base:
            url = urllib.parse.urlsplit(base)
            if (not url.hostname or url.username is not None or url.password is not None or url.query
                    or url.fragment or url.scheme != "https" and not
                    (url.scheme == "http" and url.hostname in ("127.0.0.1", "::1"))):
                raise ValueError("expected HTTPS origin or loopback HTTP")
            if "{revision}" not in url.path.split("/") or base.count("{revision}") != 1:
                raise ValueError("expected {revision} in URL path")
            self.origin = base.replace("{revision}", manifest.revision).rstrip("/") + "/"
            if resolve and url.scheme != "https":
                raise ValueError("reusing redirects requires HTTPS")
        self.path = root / pin
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock_fd = os.open(self.path, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY)
        stack.callback(os.close, self.lock_fd)
        st = os.fstat(self.lock_fd)
        if st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise ValueError("use a private cache directory")
        fcntl.flock(self.lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def backing(name, size):
            fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=self.lock_fd)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
                    or info.st_mode & 0o077):
                raise ValueError("unsafe cache file")
            os.ftruncate(fd, size)
            return fd

        self.files, self.receipts, self.done = [], [], []
        self.offsets = {}
        self.experts = {}
        for i, s in enumerate(manifest.shards):
            offset = 0
            for r in s.regions:
                self.offsets[i, r] = offset
                offset += r.count()
                if r.kind == "expert":
                    layer, part = EXPERT.fullmatch(r.tensor).groups()
                    self.experts.setdefault(layer, {})[part] = (i, r)
            self.files.append(backing(s.name + ".part", s.size))
            self.receipts.append(backing(s.name + ".ok", offset))
            self.done.append(set())
        os.fsync(self.lock_fd)
        self.stripes = [threading.Lock() for _ in range(1024)]
        self.io = threading.BoundedSemaphore(8)
        self.mu = threading.Lock()
        self.pool = stack.enter_context(ThreadPoolExecutor(max_workers=2))
        self.ahead = ahead if self.origin else 0
        self.pending = set()
        self.budget = budget
        self.spent = self.prefetched = self.reused = 0

    def block(self, i, r, k, speculative=False):
        idx = self.offsets[i, r] + k
        s = self.manifest.shards[i]
        off = r.start + k * r.block
        n = min(r.block, r.end - off)
        with self.stripes[hash((i, idx)) % len(self.stripes)]:
            if idx in self.done[i]:
                return
            want = s.digest(idx)
            with self.io:
                fd, receipt = self.files[i], self.receipts[i]
                local = os.pread(fd, n, off) if os.pread(receipt, 1, idx) == b"1" else b""
                if len(local) == n and hashlib.sha256(local).hexdigest() == want:
                    with self.mu:
                        self.reused += n
                else:
                    if not self.origin:
                        raise OSError(f"offline miss or corruption: {s.name} {off}+{n}")
                    with self.mu:
                        if self.spent + n > self.budget:
                            raise OSError("HTTP byte budget exhausted")
                        self.spent += n
                    data = self.download(self.origin + s.name, s.size, off, n)
                    if hashlib.sha256(data).hexdigest() != want:
                        raise ValueError(f"range SHA-256 mismatch: {s.name} {off}+{n}")
                    sync_write(fd, data, off)
                    sync_write(receipt, b"1", idx)
                    if speculative:
                        with self.mu:
                            self.prefetched += n
            self.done[i].add(idx)

    def prepare(self):
        jobs = [(i, r, k) for i, s in enumerate(self.manifest.shards)
                for r in s.regions if r.kind == "dense" for k in range(r.count())]
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(lambda job: self.block(*job), jobs):
                pass

    def predict(self, region, k):
        layer, _ = EXPERT.fullmatch(region.tensor).groups()
        for i, r in self.experts[layer].values():
            if r == region or k >= r.count():
                continue
            key = i, r, k
            with self.mu:
                if len(self.pending) >= self.ahead:
                    return
                if key in self.pending or self.offsets[i, r] + k in self.done[i]:
                    continue
                self.pending.add(key)
                self.pool.submit(self.prefetch, key)

    def prefetch(self, key):
        try:
            self.block(*key, speculative=True)
        except (ValueError, OSError) as exc:
            print(f"range prefetch: {exc}", file=sys.stderr)
        finally:
            with self.mu:
                self.pending.remove(key)

    def ensure(self, i, off, n):
        if not 0 <= i < len(self.files) or not 0 < n or not 0 <= off <= self.manifest.shards[i].size - n:
            raise ValueError("read outside shard")
        for r in self.manifest.shards[i].regions:
            a, b = max(r.start, off), min(r.end, off + n)
            if a >= b or r.kind == "dense":
                continue
            for k in range((a - r.start) // r.block, (b - 1 - r.start) // r.block + 1):
                if self.ahead and r.kind == "expert":
                    self.predict(r, k)
                self.block(i, r, k)
