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
            for k, groups in zip("AXYBC", (511, 640, 895, 150, 150))}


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


def checkpoints(root, mode):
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
    targets = "AY" if mode == "policy" else "AXYBC"
    if (generation != len(targets) or
            sorted(v["tokens"] for v in records.values()) != sorted(CUT[k] for k in targets)):
        raise ValueError(("wrong generation or persisted cuts", generation, records))
    return records


def trial(args, root):
    data, cmd = inputs(args.mock), command(args)
    audit_path = root / "events.bin"
    if args.audit:
        cmd = ["sh", "-c", 'log=$1; shift; exec "$@" 4>"$log"', "audit", audit_path, *cmd]
    expected, saves = expectations(args.mode)
    workers, rows = [], []
    for worker, phase in enumerate(PHASES):
        times = []
        # Interrupt the extension after one generated token, never its cold control.
        cancel = {4: 1} if args.cancel and worker == 0 else None
        start = monotonic_ns()
        results = run(cmd, [b"?", *(data[k] for k in phase)], args.steps,
                      root if args.mode != "cold" else None, times=times, cancel=cancel)
        workers.append({"wall_us": (monotonic_ns() - start) // 1000,
                        "peak_kib": times[-1]["worker_peak_kib"]})
        if args.audit:
            read_audit(audit_path, results, times, paged=True)
        if results[0][1] or len(results) != len(phase) + 1:
            raise ValueError("invalid warmup or missing responses")
        for key, (n, hit, pieces), stamp in zip(phase, results[1:], times[1:]):
            i = len(rows)
            chunk = 4 if args.mock else 512
            if hit != expected[i] or (n - 1) // chunk * chunk != CUT[key]:
                raise ValueError(("unexpected cut", args.mode, i, key, n, hit, expected[i]))
            if len(pieces) != (1 if cancel and i == 2 else args.steps):
                raise ValueError(("generation length", i))
            row = dict(worker=worker, key=key, tokens=n, hit=hit,
                       pieces=[piece.hex() for piece in pieces])
            if args.audit:
                fixed, stride = (24 + 64 + 8192 * 9 * 4, 336) if args.mock else (66158592, 23680)
                size = fixed + stride * hit if hit else 0
                if stamp["device_bytes"] != size or stamp["save"] != saves.get(i):
                    raise ValueError(("device or save path", i, size, saves.get(i), stamp))
                for field in ("device_bytes", "ids", "calls", "save"):
                    row[field] = stamp[field]
            else:
                for field in ("begin_us", "ttft_us", "request_us"):
                    row[field] = stamp[field]
            rows.append(row)
    pages = root / "ctx.pages"
    records = checkpoints(root, args.mode) if args.audit and args.mode != "cold" else {}
    return dict(records=records, mode=args.mode, audit=args.audit, mock=args.mock, cancel=args.cancel,
                workers=workers if not args.audit else [], rows=rows,
                page_blocks=pages.stat().st_blocks if pages.exists() else 0,
                binary_sha256=hashlib.sha256(args.engine.read_bytes()).hexdigest())


def verify(result, control):
    if (control["mode"] != "cold" or control["cancel"] or
            any(result[k] != control[k] for k in ("audit", "mock")) or
            len(result["rows"]) != 12 or len(control["rows"]) != 12):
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
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--cancel", action="store_true")
    cli.add_argument("--control", type=Path)
    cli.add_argument("--whole", type=Path, help="full-save audit for exact payload comparison")
    args = cli.parse_args()
    if args.mock and (args.model or args.ple) or not args.mock and not (args.model and args.ple):
        cli.error("provide both weights or use --mock")
    if not 2 <= args.steps <= 64 or args.gpu < 0 or (args.mode == "cold") != (args.control is None):
        cli.error("provide --control only and always for non-cold trials; use 2..64 steps")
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
                    any(whole["records"].get(k) != v for k, v in result["records"].items())):
                raise ValueError("saved bytes differ from full checkpoint")
        print(json.dumps(result))


if __name__ == "__main__":
    main()
