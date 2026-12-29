"""Check and time the pinned Qwen4 prefix profile. See llm-asm/README.md."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from time import monotonic_ns, time_ns

from gpu_parity import run


MODES = {
    "off": ([], "disabled"),
    "vram": (["--context-vram-only"], "VRAM"),
    "ram": (["--context-host-only"], "Host"),
    "host-file": (["--context-host-only"], "Host"),
    "combined": (["--context-cache"], "enabled"),
    "combined-file": (["--context-cache"], "enabled"),
}
PHASES = ("AABABCDA", "AX")
CANCEL_AT = (0, 2, 7)  # before a repeat, a switch, and worker restart


def prompts(mock, groups=270):
    if mock:
        cases = dict(zip("ABCD", [b"abcdefgh!", b"QRSTUVWX?", b"12345678.", b"ijklmnop:"]))
    else:
        cases = {key: lead + words * groups + b"\nAnswer:" for key, lead, words in (
            ("A", b"List colors: ", b"red blue green yellow "),
            ("B", b"Count animals: ", b"cat dog bird frog "),
            ("C", b"Find cities: ", b"Rome Paris London Berlin "),
            ("D", b"Name items: ", b"chair table shelf desk "))}
    cases["X"] = cases["A"] + b" Two examples."
    return cases


def expected(mode, counts, chunk):
    def cut(k):
        return (counts[k] - 1) // chunk * chunk
    a, b = cut("A"), cut("B")
    leaf = mode in ("vram", "combined", "combined-file")
    host = mode not in ("off", "vram")
    file = mode.endswith("-file")
    extension = counts["A"] if leaf and counts["A"] % chunk == 0 else a if host else 0
    return [0, counts["A"] if leaf else a if host else 0, 0, a if host else 0,
            b if host else 0, 0, 0, a if file else 0, a if file else 0, extension]


def read_audit(path, results, times, *, paged=False, capture=False):
    # The ABI loop is serial. Reject extra, duplicate and reordered records.
    phases = ("", "match_ns", "restore_ns", "capture_ns", "put_ns")
    records = iter(struct.iter_unpack("<IIq", path.read_bytes()))
    for req, (_, _, pieces) in enumerate(results, 1):
        size, ids, calls, last = 0, [], {}, 0
        saved = None
        transferred = 0
        while len(ids) < len(pieces):
            record = next(records, None)
            if record is None or record[0] != req:
                raise AssertionError(("missing audit ID", req, record))
            _, kind, value = record
            if capture and kind == 6:
                if ids or transferred or last != 3 or value <= 0:
                    raise AssertionError(("unexpected capture length", record))
                transferred = value
            elif paged and kind == 5:
                if ids or last != 4 or value not in (0, 1, 2):
                    raise AssertionError(("unexpected save result", record))
                last, saved = kind, value
            elif capture and kind == 7:
                if ids or last != 5 or not -1 <= value <= calls["put_ns"]:
                    raise AssertionError(("unexpected save overlap", record))
                last = kind
                times[req-1]["overlap_ns"] = value
            elif kind:
                if (ids or kind >= len(phases) or value < 0 or phases[kind] in calls or
                        kind <= last):
                    raise AssertionError(("unexpected call", record))
                last = kind
                calls[phases[kind]] = value
            elif value < 0:
                if size or ids or "restore_ns" not in calls:
                    raise AssertionError(("unexpected device readback", record))
                size = -value
            else:
                ids.append(value)
        if bool(size) != ("restore_ns" in calls) or ("capture_ns" in calls) != ("put_ns" in calls):
            raise AssertionError(("incomplete audit", req))
        if capture:
            if bool(transferred) != ("capture_ns" in calls):
                raise AssertionError(("incomplete capture", req))
            times[req-1]["capture_bytes"] = transferred
        if paged:
            if ("put_ns" in calls) != (saved is not None):
                raise AssertionError(("missing paged result", req))
            times[req-1]["save"] = saved
        times[req-1].update(ids=ids, device_bytes=size, calls=calls)
    if next(records, None) is not None or times[0]["device_bytes"]:
        raise AssertionError("unexpected audit record")


def replay(args, mode, root, cancel_after=0):
    flags, fixture = MODES[mode]
    cmd = [args.engine.resolve(), fixture] if args.mock else [
        args.engine.resolve(), "-m", args.model.resolve(), "--ple-gguf", args.ple.resolve(),
        "--gpu", str(args.gpu), "--no-mtp", "--kv-fp16", "--max-seq", "4096",
        "--prefill-chunk", "512", "--serve-abi", *flags]
    if args.audit:
        audit_path = Path(root) / "verification.bin"
        cmd = ["sh", "-c", 'log=$1; shift; exec "$@" 4>"$log"', "audit", audit_path, *cmd]
    data = prompts(args.mock, getattr(args, "groups", 270))
    path = root if mode.endswith("-file") else None
    workers = []
    for wi, phase in enumerate(PHASES):
        # Skip the warmup. Never cancel the second worker's recovery probe.
        cancel = {j+2: cancel_after for j in CANCEL_AT} if cancel_after and wi == 0 else None
        times = []
        start = monotonic_ns()
        results = run(cmd, [b"?", *(data[k] for k in phase)], args.steps, path,
                      allow_full=True, times=times, cancel=cancel)
        wall = (monotonic_ns() - start) // 1000
        if results[0][1] or len(results) != len(phase) + 1:
            raise ValueError("unexpected warmup or incomplete phase")
        if args.audit:
            read_audit(audit_path, results, times)
        workers.append((wall, times[0], list(zip(phase, results[1:], times[1:]))))
    return workers


def audit_calls(mode, i, counts, chunk, hit, times, key):
    resident = (mode in ("vram", "combined", "combined-file") and
                i in (1, 9) and hit == counts["A"])
    host = mode not in ("off", "vram") and not resident
    restore = hit > 0 and not resident
    save = host and hit < (counts[key] - 1) // chunk * chunk
    expected_calls = {name for name, need in (
        ("match_ns", host), ("restore_ns", restore),
        ("capture_ns", save), ("put_ns", save)) if need}
    calls = times["calls"]
    if (set(calls) != expected_calls or any(ns < 0 for ns in calls.values()) or
            (times["device_bytes"] > 0) != restore or times["device_bytes"] < 0):
        raise AssertionError((mode, i, key, "unexpected calls or transfer", calls))


def verify(trial, mock, audit=False, *, control=None, cancel_after=0):
    ids = {}
    checked = {}
    reference = {}
    counts = {}
    chunk = 4 if mock else 512
    if cancel_after and (control is None or not audit):
        raise ValueError("cancellation requires an uninterrupted audited control")
    for _, _, rows in (trial["off"] if control is None else control):
        for key, (count, hit, pieces), times in rows:
            if audit and ids.setdefault(key, times["ids"]) != times["ids"]:
                raise AssertionError(("unstable control IDs", key))
            if hit or count <= chunk or reference.setdefault(key, pieces) != pieces:
                raise AssertionError(("unstable or short control", key, count, hit))
            if counts.setdefault(key, count) != count:
                raise AssertionError(("inconsistent tokenization", key))
    report = {}
    for mode, workers in trial.items():
        expected_hits = expected(mode, counts, chunk)
        trace = []
        for wi, (_, _, rows) in enumerate(workers):
            for key, (count, hit, pieces), times in rows:
                want = expected_hits[len(trace)]
                stop = cancel_after if cancel_after and len(trace) in CANCEL_AT else None
                if stop and len(reference[key]) <= stop:
                    raise AssertionError((mode, wi, key, "control too short to interrupt"))
                if bool(stop) != times.get("cancelled", False) or (stop and len(pieces) != stop):
                    raise AssertionError((mode, wi, key, "missing or unexpected cancellation"))
                same = pieces == reference[key][:stop]
                if count != counts[key] or hit != want or not same:
                    raise AssertionError((mode, wi, key, "count", count, "hit", hit, "wanted", want,
                                          "same pieces", same))
                digest = hashlib.sha256(b"".join(struct.pack("<I", len(p)) + p for p in pieces))
                row = {"worker": wi, "prompt": key, "tokens": count, "cached": hit,
                       "pieces": len(pieces), "sha256": digest.hexdigest()}
                if audit:
                    readback = times["device_bytes"]
                    audit_calls(mode, len(trace), counts, chunk, hit, times, key)
                    if stop:
                        row["cancelled"] = True
                    if (times["ids"] != ids[key][:stop] or
                            (readback and checked.setdefault(hit, readback) != readback)):
                        raise AssertionError((mode, wi, key, "ID or readback mismatch", readback))
                    calls = times["calls"]
                    row.update(ids=times["ids"], device_bytes=readback)
                    if not mock:
                        row["calls"] = calls
                elif not mock:
                    row.update(times)
                trace.append(row)
        if len(trace) != len(expected_hits):
            raise AssertionError(("incomplete trace", mode))
        report[mode] = {"requests": trace}
        if not mock and not audit:
            report[mode].update(wall_us=[w[0] for w in workers], warmup=[w[1] for w in workers])
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("model", type=Path, nargs="?")
    cli.add_argument("ple", type=Path, nargs="?")
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--steps", type=int, default=16)
    cli.add_argument("--trials", type=int, default=1)
    cli.add_argument("--mock", action="store_true")
    cli.add_argument("--audit", action="store_true", help="require Q4_AUDIT=1 IDs and device readback; omit TTFT")
    cli.add_argument("--groups", type=int, default=270,
                     help="four-word repetitions (511 and 640 probe the QSA transition)")
    cli.add_argument("--paired", action="store_true",
                     help="run cold first, reversing the five cache modes on odd trials")
    cli.add_argument("--label", help="share a build label between audit and timed runs")
    cli.add_argument("--cancel-after", type=int, metavar="N",
                     help="audit recovery after cancelling three requests at token N")
    args = cli.parse_args()
    if args.cancel_after is not None and (not args.audit or not 0 < args.cancel_after < args.steps):
        cli.error("--cancel-after requires --audit and 0 < N < steps")
    if not 128 <= args.groups <= 900 or (args.mock and args.groups != 270):
        cli.error("groups must be 128..900 for hardware or 270 for the fixture")
    if (args.mock and (args.model or args.ple)) or (not args.mock and not (args.model and args.ple)):
        cli.error("supply MODEL PLE for the real engine, or --mock alone for the test fixture")
    if not 1 <= args.steps <= 256 or args.trials < 1 or args.gpu < 0:
        cli.error("expected 1..256 steps, positive trials and non-negative GPU")
    names = list(MODES)
    binary = hashlib.sha256(args.engine.read_bytes()).hexdigest()
    for i in range(args.trials):
        trial = {}
        control = None
        if args.cancel_after:
            with tempfile.TemporaryDirectory() as folder:
                control = replay(args, "off", folder)
        j = i % len(names)
        order = names[j:] + names[:j]
        if args.paired:
            order = names[:1] + (names[:0:-1] if i % 2 else names[1:])
        spans = {}
        for mode in order:
            start = time_ns()
            with tempfile.TemporaryDirectory() as folder:
                trial[mode] = replay(args, mode, folder, args.cancel_after)
            spans[mode] = [start, time_ns()]
        result = verify(trial, args.mock, args.audit,
                        control=control, cancel_after=args.cancel_after)
        meta = {} if args.mock else {"span": spans}
        if args.label:
            meta["side"] = args.label
        if args.cancel_after:
            meta["cancel_after"] = args.cancel_after
        print(json.dumps({"trial": i, "mock": args.mock, "binary_sha256": binary,
                          "steps": args.steps, "audit": args.audit, "groups": args.groups,
                          "profiles": result, **meta}), flush=True)


if __name__ == "__main__":
    main()
