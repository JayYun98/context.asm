"""Measure durable Qwen4 saves at a fixed cut; tune on disjoint prompts."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
from gpu_parity import run
from qsa_switch import command, host_profile, read_audit


def choose(grid, serial, worker):
    """Minimize sum of median paired costs at equal suffix frequencies."""
    gain = {}
    for length in grid:
        pairs = [s["ttft_us"] - w["ttft_us"] for s, w in zip(serial, worker)
                 if s["suffix"] == length]
        gain[length] = median(pairs)
    # Prefer serial on ties. One past the last bucket disables overlap.
    return max((*grid, grid[-1] + 1),
               key=lambda t: (sum(g for n, g in gain.items() if n >= t), t))


def prompt(index, tokens, overhead, mock):
    lead = f"List {index:03d}:".encode()
    if mock:
        return lead.ljust(tokens, b"x")
    return lead + b" red" * (tokens - overhead) + b"\nAnswer:"


def schedule(grid, start, repeats):
    for rep in range(repeats):
        order = grid[rep:] + grid[:rep]
        for length in (reversed(order) if rep % 2 else order):
            yield start, length
            start += 1


def measure(args, name, case, requests, *, threshold=None, audit=False):
    from context_asm import Cache

    engine = name if name != "adaptive" else f"min{threshold}"
    args.engine = args.bin / (engine + ("-audit" if audit else ""))
    args.mode = "cold" if name == "full" else "regions"
    cmd = command(args)
    cold = args.mode == "cold"
    if args.mock and not cold:
        cmd[1] = "LargeCut"
    prompts = [prompt(i, args.cut + n, args.overhead, args.mock) for i, n in requests]
    # Last request must restore a non-adjacent published cut.
    prompts.append(prompts[-3])
    print("start", case, engine, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        events, profile = root / "events", root / "profile"
        if audit:
            cmd = ["sh", "-c", 'a=$1; b=$2; shift 2; exec "$@" 4>"$a" 5>"$b"',
                   "profile", events, profile, *cmd]
        times = []
        results = run(cmd, [b"?", *prompts], 2, None if cold else root, times=times)
        if audit:
            read_audit(events, results, times, paged=True, capture=not cold)
            if not cold:
                host_profile(profile, times)
        rows = []
        for j, (i, length) in enumerate([*requests, requests[-3]], 1):
            tokens, hit, pieces = results[j]
            want = args.cut if not cold and j == len(prompts) else 0
            if tokens != args.cut + length or hit != want or len(pieces) != 2:
                raise ValueError(("unexpected response", i, length, tokens, hit, want, len(pieces)))
            stamp = times[j]
            row = dict(index=i, suffix=length, hit=hit, pieces=[p.hex() for p in pieces])
            if not audit:
                row["ttft_us"] = stamp["ttft_us"]
            else:
                row["ids"] = stamp["ids"]
                if not cold:
                    size = 24 + 64 + 8192 * 9 * 4 + 336 * args.cut if args.mock else 66158592 + 23680 * args.cut
                    if (stamp["save"] != (None if hit else 1) or
                            stamp["capture_bytes"] != (0 if hit else size) or
                            stamp["device_bytes"] != (size if hit else 0)):
                        raise ValueError(("wrong device/save path", i, stamp))
                    if not hit:
                        overlap = stamp.get("overlap_ns")
                        if threshold is not None and (overlap is None or
                                                      (overlap >= 0) != (length >= threshold)):
                            raise ValueError(("wrong worker route", i, threshold, overlap))
                        row.update(put_ns=stamp["calls"]["put_ns"], overlap_ns=overlap,
                                   host=stamp["host"]["put_ns"])
            rows.append(row)
        records = {}
        if not cold:
            with Cache.inspect(root) as store:
                entries = list(store.entries())
                if store.generation != len(requests) or len(entries) != min(8, len(requests)):
                    raise ValueError(("publication count", store.generation, len(entries)))
                if audit:
                    for ids, size in entries:
                        value = store.match(ids, exact=True)
                        if len(ids) != args.cut or not value or len(value.payload) != size:
                            raise ValueError("failed to reopen")
                        records[str(ids)] = hashlib.sha256(value.payload).hexdigest()
        result = dict(rows=rows, records=records, threshold=threshold,
                      binary=hashlib.sha256(args.engine.read_bytes()).hexdigest())
        path = args.out / f"{case}-{name}.json"
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(result) + "\n")
        tmp.replace(path)
        print("done", case, engine, len(rows)-1, flush=True)
        return result


def compare(ref, other, audit=False):
    fields = ["index", "suffix", "pieces"] + (["ids"] if audit else [])
    if len(ref["rows"]) != len(other["rows"]):
        raise ValueError("incomplete trial")
    for a, b in zip(ref["rows"], other["rows"]):
        if any(a[k] != b[k] for k in fields):
            raise ValueError(("continuation mismatch", a["index"]))
    if ref["records"] and ref["records"] != other["records"]:
        raise ValueError("different reopened checkpoints")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--ple", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir()
    args.cut = 512
    args.overhead = 0
    grid = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
    if not args.mock:
        if not args.model or not args.ple:
            parser.error("GPU runs require --model and --ple")
        args.engine = args.bin / "full"
        args.mode = "cold"
        probe = run(command(args), [b"?", prompt(100, 64, 0, False),
                                    prompt(299, 65, 0, False)], 2)
        args.overhead = probe[1][0] - 64
        if not 1 <= args.overhead < 32 or probe[2][0] != 65 + args.overhead:
            raise ValueError("unexpected tokenizer")
    train = list(schedule(grid, 100, 3))
    test = list(schedule(grid, 200, 5))
    s = measure(args, "fill", "01", train)
    w = measure(args, "overlap", "01", train)
    compare(s, w)
    threshold = choose(grid, s["rows"][:-1], w["rows"][:-1])
    print("selected", threshold, flush=True)

    # Reverse the controls' order; keep the validation inputs unseen.
    w = measure(args, "overlap", "02", test)
    a = measure(args, "adaptive", "02", test, threshold=threshold)
    compare(w, a)
    s = measure(args, "fill", "02", test)
    compare(s, w)
    sample = list(schedule(grid, 200, 3))
    cold = measure(args, "full", "03", sample, audit=True)
    before = measure(args, "prior", "03", sample, audit=True)
    compare(cold, before, True)
    for name, limit in [("fill", None), ("overlap", 1), ("adaptive", threshold)]:
        trace = measure(args, name, "03", sample, audit=True, threshold=limit)
        compare(before, trace, True)
    compare(s, measure(args, "prior", "02", test))
    print("complete", flush=True)


if __name__ == "__main__":
    main()
