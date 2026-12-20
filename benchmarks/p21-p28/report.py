"""Verify the local model receipts and derive the comparison tables."""
import argparse
from contextlib import redirect_stdout
import gzip
import io
import json
from pathlib import Path
import re
from statistics import median

import benchmark
import branch
import endurance
import probe
import sharing
from ctx_cert import require, same_ids, verify

HERE = Path(__file__).resolve().parent
DIR = HERE.parents[1] / "build/recorded/p21-p28"
NAMES = {"stories": "Stories15M Q8_0", "mamba": "Mamba 130M F16",
         "qwen35": "Qwen3.5 0.8B Q4_K_M", "qwen35-chunk": "Qwen3.5 0.8B Q4_K_M, chunk32"}


def load(path):
    blob = (DIR / path).read_bytes()
    return json.loads(gzip.decompress(blob) if path.endswith(".gz") else blob)


def engine_article():
    return (HERE.parents[1] / "docs" / "inside" / "engines.md").read_text()


def gather(prefix=""):
    rows = {}
    certs = {}
    entries = checks = generated = replays = 0
    baseline = set()
    for name in NAMES:
        cert = load(f"{prefix}receipts/{name}.json")
        counts = verify(cert)
        certs[name] = cert
        checks += counts["restored_ids"]
        entries += counts["requests"]
        timing = load(f"{prefix}timing/{name}.json.gz")
        benchmark.validate(timing, cert)
        if "baseline_sha256" in timing:
            baseline.add(timing["baseline_sha256"])
        rows[name] = {k: [] for k in (*benchmark.MODES, "restart")}
        for run in timing["runs"]:
            for group in run:
                rows[name][group["mode"]].append(group)
                for r in group["rows"]:
                    generated += len(r["ids"])
                    if r["reused"]:
                        replays += len(r["ids"])
    require(len({c["binary_sha256"] for c in certs.values()}) == 1 and len(baseline) == 1,
            "inconsistent executable hashes")
    print(f"Engine: {entries:,} requests, {checks:,} restored IDs")
    print(f"Timed: {generated:,} compared IDs, {replays:,} from restored requests")
    return certs, rows, baseline


def select(groups, label):
    key, pos = {
        "off": ("off", 2), "v1 file": ("v1", 2), "v1 RAM": ("v1", 3),
        "v1 cold": ("v1", 0), "paged cold": ("paged", 0), "paged RAM": ("paged", 2),
        "repeat": ("paged", 3), "file": ("file", 2), "mixed": ("mixed", 3),
        "ahead": ("ahead", 2), "restart": ("restart", 0),
    }[label]
    return [g["rows"][pos] for g in groups[key]]


def med(groups, label, field="ttft_us"):
    return median(r[field] for r in select(groups, label))


def compare(certs, groups_by_name):
    print("\n| Model | Reused | Off | RAM | File | Restart | Decode, off / RAM |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, groups in groups_by_name.items():
        ref = certs[name]["runs"]["off"][0]
        delays = " | ".join(f"{med(groups, mode) / 1000:,.2f}" for mode in
                            ("off", "paged RAM", "file", "restart"))
        rates = " / ".join(f"{med(groups, mode, 'decode_tps'):.2f}" for mode in ("off", "paged RAM"))
        print(f"| {NAMES[name]} | {ref['target']}/{ref['prompt_tokens']} | {delays} | {rates} |")
    for name, groups in groups_by_name.items():
        print(f"\n### {NAMES[name]}\n")
        print("| Access | TTFT ms | Min to max | Decode tok/s | Request ms |")
        print("|---|---:|---:|---:|---:|")
        for label in ("off", "v1 cold", "paged cold", "v1 file", "v1 RAM", "paged RAM", "repeat",
                      "file", "mixed", "ahead", "restart"):
            tt = [r["ttft_us"] / 1000 for r in select(groups, label)]
            print(f"| {label} | {median(tt):,.3f} | {min(tt):,.3f} to {max(tt):,.3f} | "
                  f"{med(groups, label, 'decode_tps'):.2f} | {med(groups, label, 'generation_us')/1000:,.2f} |")
        print("\nMedian process wall time (s):", ", ".join(
            f"{key} {median(g['wall_us'] for g in sessions)/1e6:.3f}" for key, sessions in groups.items()))


def compare_builds(release, baseline):
    print("\nBefore contiguous borrowing:")
    previous, old, old_baseline = gather("before/")
    print("\nAfter contiguous borrowing, before changing the default checkpoint boundary:")
    certs, groups, borrow_baseline = gather("borrow/")
    require(baseline == old_baseline == borrow_baseline, "different pre-change control")
    print("\n| Model | Old RAM repeat | New RAM repeat | Old v1 RAM | New v1 RAM |")
    print("|---|---:|---:|---:|---:|")
    for name, cert in certs.items():
        for key in ("prompts_sha256", "model_sha256", "boundary", "steps"):
            require(previous[name][key] == cert[key], f"{key} differs between builds")
            if key != "boundary":
                require(release[name][key] == cert[key], f"{key} differs in final release")
        for a, b in zip(previous[name]["runs"]["off"], cert["runs"]["off"]):
            same_ids(name, a["ids"], b["ids"])
        for a, b in zip(cert["runs"]["off"], release[name]["runs"]["off"]):
            same_ids(name, a["ids"], b["ids"])
        values = [med(sample[name], key) / 1000 for key in ("repeat", "v1 RAM")
                  for sample in (old, groups)]
        print(f"| {NAMES[name]} | " + " | ".join(f"{x:,.3f}" for x in values) + " |")


def check_devices(certs):
    logs = load("metal.json")
    require(set(logs) == set(NAMES) - {"qwen35-chunk"}, "missing Metal run")
    for name, receipt in logs.items():
        cert = certs[name]
        ref = cert["runs"]["off"][0]
        require(receipt["model_sha256"] == cert["model_sha256"] and receipt["equal"] is True and
                receipt["binary_sha256"] == cert["binary_sha256"] and
                receipt["reused"] == ref["target"], "wrong device receipt")
        payload = cert["runs"]["v1"][0]["saved_bytes"]
        pages = (payload + 65535) // 65536
        expected = (pages, payload, pages, payload, 80 + 4 * ref["target"] + payload)
        observed = tuple(map(int, re.findall(r"\b\d+\b", receipt["log"][1])))
        require(observed == expected and receipt["log"][1].endswith("byte v1 record equal"),
                f"{name}: incomplete device transfer")
        same_ids("Metal " + name, receipt["ids"], ref["ids"])
    print(f"\nMetal: {sum(len(row['ids']) for row in logs.values())} matching IDs")


def check_tables(certs, groups):
    """Keep published medians and ranges in sync with the archived inputs."""
    output = io.StringIO()
    with redirect_stdout(output):
        compare(certs, groups)
    tables = output.getvalue().strip()
    details = (HERE / "REPORT.md").read_text()
    require(tables.split("\n\n", 1)[0] in engine_article(), "engine article timing summary differs from raw data")
    require(tables in details, "REPORT timings or ranges differ from raw data")
    manifest = dict(line.split(maxsplit=1)[::-1] for line in
                    (DIR / "runtime.sha256").read_text().splitlines())
    require(manifest.get("ctx-llama") == certs["stories"]["binary_sha256"],
            "archived runtime does not match the timed executable")


def check_resume(pressure):
    """A second collector continued the same prefix, not part of the totals."""
    replay = load("resumed.json.gz")
    with redirect_stdout(io.StringIO()):
        endurance.summarize(replay, DIR / "receipts")
    index = replay["resumes"][-1]["after"]
    require(0 < index < len(pressure["blocks"]) and len(replay["blocks"]) == index + 1
            and replay["blocks"][:index] == pressure["blocks"][:index],
            "resume changed a completed pair")
    total = 0
    for a, b in zip(pressure["blocks"][index]["sessions"], replay["blocks"][index]["sessions"]):
        require(all(a[k] == b[k] for k in ("tags", "flags", "ids_sha256", "stats", "extent")),
                "resume changed the stream or cache outcome")
        require([r[:3] for r in a["samples"]] == [r[:3] for r in b["samples"]],
                "resume changed the per-request source, reuse or prefetch")
        total += len(a["tags"])
    print(f"Independent continuation after {index} pairs: {total:,} requests matched")


def check_extensions(certs):
    """Compare each policy to its own controls, on the same model and input set."""
    checks = []
    for name in ("stories", "mamba", "qwen35"):
        whole = certs[name]
        aligned = certs["qwen35-chunk"] if name == "qwen35" else load(f"prefix/{name}.json")
        for key in ("prompts_sha256", "model_sha256", "binary_sha256", "steps"):
            require(whole[key] == aligned[key], f"{name}: different {key} for extension test")
        require(whole["boundary"] == "prompt" and aligned["boundary"] == "chunk32",
                "expected both exact and aligned extension results")
        checks.extend([verify(whole), verify(aligned)])
        ext = aligned["runs"]["paged"][-1]
        restart = aligned["runs"]["extension_restart"][0]
        require(ext["prompt_tokens"] == whole["runs"]["paged"][-1]["prompt_tokens"],
                "extension input changed between policies")
        print(f"{name}: {ext['prompt_tokens']} tokens, reused {ext['reused']} on extension, "
              f"{restart['reused']} after restart")
    print(f"All policies: {sum(c['requests'] for c in checks):,} requests, "
          f"{sum(c['restored_ids'] for c in checks):,} matching restored IDs")


def main(args):
    certs, groups, baseline = gather()
    compare(certs, groups)
    if args.check_docs:
        check_tables(certs, groups)
    if args.check_docs or (DIR / "prefix").is_dir():
        check_extensions(certs)
    if args.check_docs or (DIR / "before").is_dir() or (DIR / "borrow").is_dir():
        compare_builds(certs, baseline)
    if args.check_docs or (DIR / "metal.json").exists():
        check_devices(certs)
    probes = set()
    for name, cert in certs.items():
        if name != "qwen35-chunk":
            share = load(f"sharing/{name}.json")
            require(share["model_sha256"] == cert["model_sha256"] and
                    share["binary_sha256"] == cert["binary_sha256"], "different page sizing inputs")
            sharing.check(share)
            branch.check(load(f"branch/{name}.json.gz"), share)
        diagnostic = load(f"probe/{name}.json")
        probes.add(diagnostic["binary_sha256"])
        probe.summarize(cert, diagnostic)
    require(len(probes) == 1 and certs["stories"]["binary_sha256"] not in probes,
            "expected a single, separately instrumented diagnostic executable")
    pressure = json.loads(gzip.decompress(args.pressure.read_bytes())) if args.pressure else load("pressure.json.gz")
    require(not pressure["short"] and len(pressure["blocks"]) >= len(NAMES),
            "incomplete pressure rotation")
    output = io.StringIO()
    with redirect_stdout(output):
        endurance.summarize(pressure, DIR / "receipts")
    summary = output.getvalue()
    print(summary, end="")
    endurance.check_duration(pressure, args.min_seconds, args.request_seconds, args.full_grid)
    if args.check_docs and not args.pressure:
        table = summary[summary.index("| Profile |"):].strip()
        require(table in (HERE / "REPORT.md").read_text(), "pressure percentiles differ from raw data")
        total = sum(len(s["samples"]) * certs[b["name"]]["steps"]
                    for b in pressure["blocks"] for s in b["sessions"])
        require(f"{total:,} generated IDs" in engine_article(), "engine article pressure count differs from raw data")
    if args.check_docs or (DIR / "resumed.json.gz").is_file():
        check_resume(pressure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DIR)
    parser.add_argument("--pressure", type=Path, help="use a separately resumed trace without replacing the original")
    parser.add_argument("--min-seconds", type=int, default=0, help="required pressure duration")
    parser.add_argument("--request-seconds", type=int, default=0, help="required time in requests")
    parser.add_argument("--full-grid", action="store_true", help="require every page size and RAM budget")
    parser.add_argument("--check-docs", action="store_true", help="also check repository tables and runtime")
    args = parser.parse_args()
    DIR = args.directory
    main(args)
