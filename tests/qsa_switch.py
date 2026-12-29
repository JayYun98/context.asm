"""One indexed Qwen4 trial, with private fresh pages and an actual restart."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from time import monotonic_ns

from gpu_parity import run
from qwen4_switch import prompts, read_audit

PHASES = ("ABXCYBACY", "YBX")
CUT = dict(A=2048, X=2560, Y=3584, B=512, C=512)
# Synthetic decision boundary, not a fitted price. Smaller pages per fixture cut.
PRICES = (12, 30, 100, 1, 50, 5)
MOCK_PRICES = (1, 1, 1, 1, 63, 1)


def inputs(mock):
    if mock:
        return {k: (b"a" if k in "AXY" else k.encode()) * n + b"?" for k, n in CUT.items()}
    return {k: prompts(False, groups)["A" if k in "AXY" else k]
            for k, groups in zip("AXYBC", (512, 640, 895, 150, 150))}


def command(args):
    if args.mock:
        cmd = [args.engine.resolve(), "disabled" if args.mode == "cold" else "Indexed"]
    else:
        cmd = [args.engine.resolve(), "-m", args.model.resolve(), "--ple-gguf",
               args.ple.resolve(), "--gpu", str(args.gpu), "--no-mtp", "--kv-fp16",
               "--max-seq", "4096", "--prefill-chunk", "512", "--serve-abi"]
        if args.mode != "cold":
            cmd += ["--context-host-only"]
    if args.mode == "policy":
        cmd += list(map(str, MOCK_PRICES)) if args.mock else ["--context-costs", *map(str, PRICES)]
    return cmd


def expectations(mode):
    selective = mode == "policy"
    a, x, y, b, c = (CUT[k] for k in "AXYBC")
    if mode == "cold":
        return [0] * 12, {}
    if selective:
        return [0, 0, a, 0, a, 0, a, 0, y, y, 0, a], {0: 1, 4: 2}
    extension = 1 if mode == "full" else 2
    return [0, 0, a, 0, x, b, a, c, y, y, b, x], {0: 1, 1: 1, 2: extension, 3: 1, 4: extension}


def checkpoints(root, mode, cuts):
    from context_asm import Cache

    records = {}
    with Cache.inspect(root) as store:
        generation = store.generation
        for ids, size in store.entries():
            hit = store.match(ids, exact=True)
            if not hit or len(hit.payload) != size:
                raise ValueError(("failed to reopen", len(ids), size))
            pos, _, profile = struct.unpack_from("<QQQ", hit.payload)
            if pos != len(ids) or not (profile & (1 << 59)):
                raise ValueError(("missing indexed profile", pos))
            key = hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()
            records[key] = dict(tokens=pos, bytes=size, sha256=hashlib.sha256(hit.payload).hexdigest())
    targets = "AY" if mode == "policy" else cuts
    if (generation != len(targets) or
            sorted(v["tokens"] for v in records.values()) != sorted(cuts[k] for k in targets)):
        raise ValueError(("wrong generation or persisted cuts", generation, records))
    return records


def host_profile(path, times):
    # One record per host call. Audit phase order comes from independent FD 4.
    kinds = ("pread", "pwrite", "fdatasync", "fsync", "discard", "hash", "copy")
    rows = iter(struct.iter_unpack("<22Q", path.read_bytes()))
    for stamp in times:
        stats = {}
        for phase, name in ((1, "match_ns"), (4, "put_ns")):
            if name not in stamp["calls"]:
                continue
            row = next(rows, None)
            if not row or row[0] != phase:
                raise ValueError("missing or reordered host sample")
            stats[name] = {k: dict(zip(("calls", "bytes", "ns"), row[i:i+3]))
                           for k, i in zip(kinds, range(1, 22, 3))}
        stamp["host"] = stats
    if next(rows, None) is not None:
        raise ValueError("unexpected host samples")


def trial(args, root):
    cmd = command(args)
    data, phases, cuts = inputs(args.mock), PHASES, CUT
    if args.agent:
        phases, cuts = ("ABCXYZ", "XYZ"), {}
        if args.mock:
            data = {k: seed.encode() * n + b"?" for k, seed, n in
                    zip("ABCXYZ", "ABCABC", (152, 148, 112, 308, 288, 228))}
        else:
            raw = args.agent.read_bytes()
            if hashlib.sha256(raw).hexdigest() != "b608ed395266e49071d22cc6d5102bac45c5c20e042143c6dc619154ab74a28b":
                raise ValueError("expected pinned agent_inputs.py output")
            data = {k: v.encode() for k, v in json.loads(raw).items()}
    regions = args.mode in ("regions", "policy")
    audit_path = root / "events.bin"
    if args.audit:
        if args.host_profile:
            profile = root / "host.bin"
            cmd = ["sh", "-c", 'a=$1; b=$2; shift 2; exec "$@" 4>"$a" 5>"$b"',
                   "profile", audit_path, profile, *cmd]
        else:
            cmd = ["sh", "-c", 'log=$1; shift; exec "$@" 4>"$log"', "audit", audit_path, *cmd]
    expected, saves = expectations(args.mode)
    workers, rows = [], []
    for worker, phase in enumerate(phases):
        times = []
        # Interrupt the extension after one generated token, never its cold control.
        cancel = {4: 1} if args.cancel and worker == 0 else None
        start = monotonic_ns()
        results = run(cmd, [b"?", *(data[k] for k in phase)], args.steps,
                      root if args.mode != "cold" else None, times=times, cancel=cancel)
        workers.append({"wall_us": (monotonic_ns() - start) // 1000,
                        "peak_kib": times[-1]["worker_peak_kib"]})
        if args.audit:
            read_audit(audit_path, results, times, paged=True, capture=regions)
            if args.host_profile:
                host_profile(profile, times)
        if results[0][1] or len(results) != len(phase) + 1:
            raise ValueError("invalid warmup or missing responses")
        for key, (n, hit, pieces), stamp in zip(phase, results[1:], times[1:]):
            i = len(rows)
            chunk = 4 if args.mock else 512
            cut = (n - 1) // chunk * chunk
            if args.agent:
                # Derive the boundary from the actual tokenizer. Never infer
                # a hit or a successful append from the reported hit itself.
                prefix = "ABCXYZ"[i - 3] if i >= 3 else None
                want = cuts[prefix] if prefix and args.mode != "cold" else 0
                if not cut or (3 <= i < 6 and cut <= cuts[prefix]):
                    raise ValueError(("missing agent extension", key, n))
                cuts.setdefault(key, cut)
                if args.mode != "cold" and i < 6:
                    saves[i] = 1 if i < 3 or args.mode == "full" else 2
            else:
                want = expected[i]
            if hit != want or cut != cuts[key]:
                raise ValueError(("unexpected cut", args.mode, i, key, n, hit, want))
            if len(pieces) != (1 if cancel and i == 2 else args.steps):
                raise ValueError(("generation length", i))
            row = dict(worker=worker, key=key, tokens=n, hit=hit,
                       pieces=[piece.hex() for piece in pieces])
            if args.audit:
                fixed, stride = (24 + 64 + 8192 * 9 * 4, 336) if args.mock else (66158592, 23680)
                size = fixed + stride * hit if hit else 0
                if stamp["device_bytes"] != size or stamp["save"] != saves.get(i):
                    raise ValueError(("device or save path", i, size, saves.get(i), stamp))
                if regions:
                    keep = hit if args.partial else 0
                    want = fixed + stride * (cut - keep) if i in saves else 0
                    if stamp["capture_bytes"] != want:
                        raise ValueError(("capture length", i, want, stamp))
                    row["capture_bytes"] = want
                if "overlap_ns" in stamp:
                    row["overlap_ns"] = stamp["overlap_ns"]
                if args.host_profile:
                    row["host"] = stamp["host"]
                for field in ("device_bytes", "ids", "calls", "save"):
                    row[field] = stamp[field]
            else:
                for field in ("begin_us", "ttft_us", "request_us"):
                    row[field] = stamp[field]
            rows.append(row)
    pages = root / "ctx.pages"
    records = checkpoints(root, args.mode, cuts) if args.audit and args.mode != "cold" else {}
    return dict(records=records, mode=args.mode, partial=args.partial, agent=bool(args.agent),
                audit=args.audit, mock=args.mock, cancel=args.cancel,
                workers=workers if not args.audit else [], rows=rows,
                page_blocks=pages.stat().st_blocks if pages.exists() else 0,
                binary_sha256=hashlib.sha256(args.engine.read_bytes()).hexdigest())


def verify(result, control):
    count_rows = 9 if result["agent"] else 12
    if (control["mode"] != "cold" or control["cancel"] or
            any(result[k] != control[k] for k in ("audit", "mock", "agent")) or
            len(result["rows"]) != count_rows or len(control["rows"]) != count_rows):
        raise ValueError("need a matching uninterrupted cold control")
    for i, (row, ref) in enumerate(zip(result["rows"], control["rows"])):
        count = 1 if i == 2 and result["cancel"] else len(ref["pieces"])
        if ref["hit"] or any(ref[k] != row[k] for k in ("worker", "key", "tokens")):
            raise ValueError(("input mismatch", i))
        for k in (("pieces", "ids") if result["audit"] else ("pieces",)):
            if not count or row[k] != ref[k][:count]:
                raise ValueError(("continuation mismatch", i, k))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("mode", choices=("cold", "full", "regions", "policy"))
    cli.add_argument("--model", type=Path)
    cli.add_argument("--ple", type=Path)
    cli.add_argument("--mock", action="store_true")
    cli.add_argument("--gpu", type=int, default=0)
    cli.add_argument("--steps", type=int, default=4)
    cli.add_argument("--agent", type=Path, help="pinned coding inputs; --mock uses a byte fixture")
    cli.add_argument("--host-profile", action="store_true", help="collect host call counters on FD 5")
    cli.add_argument("--partial", action="store_true", help="require suffix-only indexed captures")
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--cancel", action="store_true")
    cli.add_argument("--control", type=Path)
    cli.add_argument("--whole", type=Path, help="full-save audit for exact payload comparison")
    args = cli.parse_args()
    if args.mock and (args.model or args.ple) or not args.mock and not (args.model and args.ple):
        cli.error("provide both weights or use --mock")
    if not 2 <= args.steps <= 64 or args.gpu < 0 or (args.mode == "cold") != (args.control is None):
        cli.error("provide --control only and always for non-cold trials; use 2..64 steps")
    if args.host_profile and (not args.audit or args.mode != "regions"):
        cli.error("host profiles require an instrumented regions audit")
    if args.agent and (args.cancel or args.mode == "policy"):
        cli.error("agent replay uses uninterrupted, unpriced requests")
    if args.partial and args.mode not in ("regions", "policy"):
        cli.error("--partial requires regions or policy")
    if args.cancel and (not args.audit or args.mode == "cold"):
        cli.error("cancellation is an audit against an uninterrupted cold worker")
    with tempfile.TemporaryDirectory() as folder:
        result = trial(args, Path(folder))
        verify(result, json.loads(args.control.read_text()) if args.control else result)
        if args.audit and args.mode in ("regions", "policy"):
            if not args.whole:
                cli.error("supply --whole with the audited full-save result")
            whole = json.loads(args.whole.read_text())
            if (whole["mode"] != "full" or not whole["audit"] or whole["mock"] != args.mock or
                    whole["agent"] != bool(args.agent) or
                    any(whole["records"].get(k) != v for k, v in result["records"].items())):
                raise ValueError("saved bytes differ from full checkpoint")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
