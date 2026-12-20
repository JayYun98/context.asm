"""Publish a GGUF index or run context-ds41 against an immutable range cache."""
import argparse
import os
from pathlib import Path
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
from contextlib import ExitStack

from range_manifest import Manifest, layout, parser, publish
from range_store import Store


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(60)
        try:
            i, off, n = struct.unpack("<QQQ", self.rfile.read(24))
            self.server.store.ensure(i, off, n)
            self.wfile.write(b"K")
        except (ValueError, OSError, struct.error) as exc:
            print(f"range read: {exc}", file=sys.stderr)


class Server(socketserver.ThreadingUnixStreamServer):
    request_queue_size = 128


def serve(stack, work, store):
    sock = str(work / "range.sock")
    server = stack.enter_context(Server(sock, Handler))
    server.store = store
    worker = threading.Thread(target=server.serve_forever, args=(0.05,))
    worker.start()
    stack.callback(worker.join)
    stack.callback(server.shutdown)
    return sock


def weights_dir(work, store, pack):
    weights = work / "weights"
    weights.mkdir()
    for s in store.manifest.shards:
        link = weights / s.name
        link.symlink_to(store.path / (s.name + ".part"))
        if tuple(layout(pack, link, s.size, replay=store.manifest.version == 2)) != s.regions:
            raise ValueError(f"manifest differs from GGUF: {s.name}")
    return weights


def descriptor(pack, store, pin):
    with (pack / ".ranges").open("x") as f:
        print(pin, len(store.files), file=f)
        for fd, s in zip(store.files, store.manifest.shards):
            st = os.fstat(fd)
            lazy = [r for r in s.regions if r.kind != "dense"]
            print(st.st_dev, st.st_ino, s.size, len(lazy), file=f)
            for r in lazy:
                print(r.start, r.end, file=f)


def run(args):
    probe = subprocess.run([args.runner, "--ranges"], stdout=subprocess.PIPE)
    if probe.returncode or probe.stdout.strip() != b"ds41-ranges-v1":
        raise ValueError("expected context-ds41 built with CTX_DS41_RANGES=ON")
    manifest = Manifest.load(args.manifest, args.revision, args.pin)
    gguf = parser(args.maya)
    with ExitStack() as stack:
        store = Store(stack, args.cache.resolve(), manifest, args.pin, args.base,
                      args.prefetch, args.budget, args.resolve_once)
        store.prepare()
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ds41-"))).resolve()
        weights = weights_dir(work, store, gguf)
        pack = work / "pack"
        subprocess.run([sys.executable, "-B", args.maya / "tools/ds4/pack_gguf.py",
                        "--model", weights, "--out", pack], check=True, stdout=sys.stderr)
        files = [line.split()[2] for line in (pack / "tensors.txt").read_text().splitlines()
                 if line.startswith("file ")]
        if files != [s.name for s in manifest.shards]:
            raise ValueError("expected one original GGUF set")
        descriptor(pack, store, args.pin)
        sock = serve(stack, work, store)
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DS4_", "MAYA_DS4_"))}
        env.update(DS4_STREAM="0", DS4_LAND="0", DS4_STORE_PRELOAD="0", DS4_AHEAD="0",
                   DS4_WARM_CAP_GB="0", DS4_PROMPT_EG_AHEAD="0", DS4_PATH_PICK="0",
                   DS4_CHUNK_MIN="1048577", CTX_DS41_RANGE_SOCKET=sock)
        rc = subprocess.run([args.runner, "--ranges", pack, *args.driver_args], env=env,
                            pass_fds=(store.lock_fd,)).returncode
    print(f"ranges: http_requested={store.spent} prefetched={store.prefetched} "
          f"verified_local={store.reused}", file=sys.stderr)
    return rc


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    index = sub.add_parser("publish")
    launch = sub.add_parser("run")
    for p in (index, launch):
        p.add_argument("--maya", required=True, type=Path)
        p.add_argument("--revision", required=True)
        p.add_argument("--manifest", required=True, type=Path)
    index.add_argument("--weights", required=True, type=Path)
    index.add_argument("--sums", required=True, type=Path)
    launch.add_argument("--pin", required=True, help="trusted SHA-256 of manifest")
    launch.add_argument("--cache", required=True, type=Path)
    source = launch.add_mutually_exclusive_group(required=True)
    source.add_argument("--base", help="HTTPS directory URL with {revision} path segment")
    source.add_argument("--offline", action="store_true")
    launch.add_argument("--resolve-once", action="store_true", help="pool HTTPS reads after a shard-wide HEAD redirect")
    launch.add_argument("--prefetch", type=int, choices=range(9), default=2)
    launch.add_argument("--budget", type=int, default=2**63 - 1, help="HTTP payload cap in bytes")
    launch.add_argument("runner")
    launch.add_argument("driver_args", nargs="+", help="CPU_THREADS CACHE_GB CONTEXT [PRIVATE_DIR]")
    args = cli.parse_args()
    if args.command == "publish":
        print(publish(args.maya, args.weights, args.sums, args.revision, args.manifest))
        return 0
    if len(args.driver_args) not in (3, 4) or args.budget < 0 or args.base == "":
        cli.error("expected nonnegative budget, valid source and CPU_THREADS CACHE_GB CONTEXT [PRIVATE_DIR]")
    return run(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, TypeError, ValueError, struct.error, subprocess.CalledProcessError) as exc:
        sys.exit(f"ds41 ranges: {exc}")
