"""Run a paired ordinary-KV comparison in fresh, disposable directories."""
import argparse
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def cold_hint(root):
    # Advice is a request, not an observation of eviction.
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return "unsupported"
    status = "no_files"
    for p in root.rglob("*"):
        if p.is_file() and not p.is_symlink():
            with p.open("rb") as f:
                try:
                    os.fsync(f.fileno())
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except NotImplementedError:
                    return "unsupported"
                except OSError as e:
                    if e.errno not in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM):
                        raise
                    return "unsupported"
                status = "requested"
    return status


def valid_counter(count):
    return count is None or (type(count) is int and 0 <= count < 2**64)


def read_evidence(count, payload):
    """Compare only this worker's reopen read_bytes delta with the logical state."""
    if count is None:
        return "unavailable"
    if not valid_counter(count):
        raise ValueError(f"invalid read_bytes: {count!r}")
    if count == 0:
        return "zero"
    return "partial" if count < payload else "at_least_payload"


def describe(store, size, percent, catalog, trial, single):
    n = 1 if catalog else 256 if single else size * 128
    width = 8192 if catalog or not single else size * 4096
    return {"store": store, "bytes": n * width, "row_bytes": width, "tokens": n, "percent": percent,
            "added_tokens": (n * percent + 99) // 100, "catalog": catalog, "trial": trial}


def phases(catalog, percent, phase):
    needed = {"open"}
    if catalog:
        if phase != "write":
            needed.update(["catalog_check", "lookup_128"])
    elif phase == "write":
        needed.add("live")
        needed.update(["parent", "append"] if percent else ["full"])
    else:
        needed.add("reopen")
    return needed


def replay(binary, root, store, size, percent, catalog, trial, single):
    case = describe(store, size, percent, catalog, trial, single)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        directory = Path(tmp)
        for phase in (("write", "warm") if catalog else ("write", "warm", "advised")):
            evidence = {}
            if phase == "advised":
                evidence["advice"] = cold_hint(directory)
            cmd = [str(binary), store, tmp, str(size), str(percent), str(catalog),
                   "write" if phase == "write" else "read", "single" if single else "many"]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode:
                raise RuntimeError((case, phase, result.returncode, result.stderr[-600:]))
            rows = [json.loads(line) for line in result.stdout.splitlines()]
            if not rows or rows[-1].get("verified") is not True:
                raise ValueError(f"unverified {case} {phase}")
            stats = {r["phase"]: r for r in rows if "phase" in r}
            needed = phases(catalog, percent, phase)
            if set(stats) != needed or len(stats) != sum("phase" in r for r in rows):
                raise ValueError((case, phase, set(stats), needed))
            if "reopen" in stats:
                evidence["read_evidence"] = read_evidence(stats["reopen"]["read_bytes"], case["bytes"])
            yield dict(case, run=phase, stats=stats, peak_kib=rows[-1]["peak_kib"],
                       cuts=[r["checkpoints"] for r in rows if "checkpoints" in r], **evidence)


def matrix(cli):
    cli.add_argument("--sizes", type=int, nargs="+", default=[128, 512, 1024])
    cli.add_argument("--percent", type=int, nargs="+", default=[0, 1, 10, 50])
    cli.add_argument("--catalog", type=int, nargs="*", default=[1, 16, 256, 1024])
    cli.add_argument("--trials", type=int, default=3)
    choice = cli.add_mutually_exclusive_group()
    choice.add_argument("--store", choices=["kvpack-plain", "kvpack"], default="kvpack-plain")
    choice.add_argument("--baseline-context", type=Path,
                        help="compare the same workload on a previous binary instead of kvpack")
    cli.add_argument("--single-cut", action="store_true",
                     help="256 tokens per final state, scaling the packed row width")
    args = cli.parse_args()
    if args.baseline_context:
        args.store = "context-base"
    if (args.trials < 1 or not all(1 <= s <= 1024 for s in args.sizes + args.catalog)
            or not all(0 <= q <= 50 for q in args.percent)):
        cli.error("invalid matrix")
    cases = [(mb, q, 0) for mb in args.sizes for q in args.percent]
    cases.extend((1, 0, n) for n in args.catalog)
    if len(set(cases)) != len(cases):
        cli.error("duplicate cases")
    return args, cases


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, required=True)
    args, cases = matrix(cli)
    stores = ["context", args.store]
    with args.output.open("x") as f:
        for trial in range(args.trials):
            for i, (size, pct, catalog) in enumerate(cases):
                if shutil.disk_usage(args.root).free < (size * 2 + 256) << 20:
                    raise OSError("insufficient scratch space")
                for store in (stores if (trial+i) % 2 == 0 else stores[::-1]):
                    print(trial, store, size, pct, catalog, flush=True)
                    baseline = store == "context-base"
                    binary = args.baseline_context if baseline else args.binary
                    for row in replay(binary.resolve(), args.root.resolve(),
                                      "context" if baseline else store,
                                      size, pct, catalog, trial, args.single_cut):
                        print(json.dumps(dict(row, store=store)), file=f, flush=True)


if __name__ == "__main__":
    main()
