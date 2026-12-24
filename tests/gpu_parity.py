"""Compare ABI TOKEN frames across cold, switched and restarted Qwen4 sessions."""
import argparse
import hashlib
import os
from pathlib import Path
import select
import struct
import subprocess
import tempfile
import time


def exchange(child, kind, request, payload=b""):
    child.stdin.write(struct.pack("<IIQ", kind, len(payload), request) + payload)
    child.stdin.flush()
    deadline = time.monotonic() + 180

    def read(size):
        value = bytearray()
        while len(value) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([child.stdout], [], [], remaining)[0]:
                raise TimeoutError("ABI timeout")
            piece = os.read(child.stdout.fileno(), size - len(value))
            if not piece:
                raise EOFError("engine exited during request")
            value.extend(piece)
        return bytes(value)

    reply, size, rid = struct.unpack("<IIQ", read(16))
    if rid != request or size > 4096:
        raise ValueError((reply, size, rid))
    return reply, read(size)


def run(cmd, prompts, limit, directory=None, *, allow_full=False, times=None, cancel=None):
    # Keys are one-based ABI request IDs, values are delivered token counts.
    cancel = cancel or {}
    if any(not 1 <= req <= len(prompts) or not 0 < n < limit for req, n in cancel.items()):
        raise ValueError("cancellation must interrupt an active request")
    if directory:
        cmd = ["sh", "-c", 'dir=$1; shift; exec "$@" 3<"$dir"', "test", directory, *cmd]
    child = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    results = []
    try:
        for i, prompt in enumerate(prompts, 1):
            start = time.monotonic_ns()
            kind, ready = exchange(child, 0x1001, i, struct.pack("<If", limit, 0.) + prompt)
            if kind != 0x1101:
                raise ValueError(("BEGIN", kind))
            count, cached = struct.unpack("<II", ready)
            ready_ns = time.monotonic_ns()
            if count < 1 or not 0 <= cached <= count or (cached == count and not allow_full):
                raise ValueError((count, cached))
            pieces = []
            stop = cancel.get(i)
            for _ in range(limit + 1):
                kind, piece = exchange(child, 0x1002, i)
                if kind == 0x1103 and not piece:
                    if stop:
                        raise ValueError(("END before CANCEL", i, len(pieces), stop))
                    break
                if kind != 0x1102:
                    raise ValueError(("NEXT", kind))
                if not pieces:
                    first_ns = time.monotonic_ns()
                pieces.append(piece)
                if len(pieces) == stop:
                    kind, ack = exchange(child, 0x1003, i)
                    if kind != 0x1104 or ack:
                        raise ValueError(("CANCEL acknowledgement", i, kind, len(ack)))
                    break
            else:
                raise ValueError("missing END")
            if not pieces or not any(pieces):
                raise ValueError("empty generation")
            if times is not None:
                times.append({"begin_us": (ready_ns - start) // 1000,
                              "ttft_us": (first_ns - start) // 1000,
                              "request_us": (time.monotonic_ns() - start) // 1000})
                if stop:
                    times[-1]["cancelled"] = True
            results.append((count, cached, pieces))
        if times is not None:
            # Sample after the last reply while the worker still owns its mappings.
            with open(f"/proc/{child.pid}/status") as status:
                for line in status:
                    if line.startswith("VmHWM:"):
                        times[-1]["worker_peak_kib"] = int(line.split()[1])
        child.stdin.close()
        if child.wait(timeout=10):
            raise RuntimeError("engine failed")
        return results
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        child.stdin.close()
        child.stdout.close()


def compare(base, switched, restarted):
    for idx, ((n, zero, expected), (m, hit, actual)) in enumerate(zip(base, switched)):
        if n != m or zero or expected != actual or (hit > 0) != (idx == 2):
            raise AssertionError(("A/B/A mismatch", idx, n, m, zero, hit))
    if len(base) != 3 or len(switched) != 3 or base[0] != base[2]:
        raise AssertionError("inconsistent cold A/B/A")
    if restarted is not None and restarted != [switched[2]]:
        raise AssertionError("restart did not reproduce A")
    for n, hits, pieces in switched:
        digest = hashlib.sha256(b"".join(struct.pack("<I", len(p)) + p for p in pieces))
        print(f"prompt={n} cached={hits} pieces={len(pieces)} sha256={digest.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("ple", type=Path)
    parser.add_argument("--disk", action="store_true", help="require a disk-enabled build")
    parser.add_argument("--gpu", type=int, default=0, help="PCI-sorted llm.asm device index")
    args = parser.parse_args()
    cmd = [args.engine.resolve(), "-m", args.model.resolve(), "--ple-gguf", args.ple.resolve(),
           "--gpu", str(args.gpu), "--no-mtp", "--kv-fp16", "--max-seq", "4096",
           "--prefill-chunk", "512", "--serve-abi"]
    a = b"List the colors in this text: " + b"red blue green yellow " * 270 + b"\nAnswer:"
    b = b"Count the animals in this text: " + b"cat dog bird frog " * 270 + b"\nAnswer:"
    base = run(cmd, [a, b, a], 64)
    with tempfile.TemporaryDirectory() as tmp:
        path = tmp if args.disk else None
        enabled = cmd + ["--context-cache"]
        switched = run(enabled, [a, b, a], 64, path)
        restart = run(enabled, [a], 64, path) if args.disk else None
        compare(base, switched, restart)
