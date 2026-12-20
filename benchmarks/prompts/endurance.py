#!/usr/bin/env python3
"""Run bounded, rotating working sets. Verify full streams, restarts and budgets."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import threading
import time

from benchmark import atomic_save, check_response, execute, integer, require, sha256, verify
from ctx_top import load as read_snapshot
from ctx_workload import EXT_B, PROMPTS

SCHEMA = "context.asm/pressure/1"
RECEIPTS = Path(__file__).resolve().parents[2] / "build/recorded/prompts/receipts"
# The extra prompt needs a third checkpoint even when A and X share a chunk.
TEXT = dict(PROMPTS, D=EXT_B)
PROFILES = ("stories", "mamba", "qwen35", "qwen35-chunk")
LENGTHS = (512, 128, 32, 32)
SOURCES = ("cold", "ram", "file", "mixed")
PAGE_SIZES = (65536, 4096, 262144, 16384)
GRID = len(PROFILES) * len(PAGE_SIZES) * 4  # Four RAM policies per page size.
FIELDS = ("source", "reused", "prefetched", "ttft_us", "generation_us")


def trace(seed, length):
    rng = random.Random(seed)
    # Force a prefix extension, multiple replacements and a repeat. Both
    # processes end on A so the next process must reopen A from the file.
    fixed = "AABAXXDBBDXA"
    return fixed + "".join(rng.choices("ABXD", weights=(5, 3, 2, 1), k=length-len(fixed)-2)) + "AA"


def settings(number, cert):
    page = PAGE_SIZES[number % len(PAGE_SIZES)]
    largest = max(r["saved_bytes"] for r in cert["runs"]["v1"])
    full = math.ceil(largest / page) * page
    cap = (full, 0, page, min(64 << 20, full * 3))[(number // len(PAGE_SIZES) + number) % 4]
    options = ["--paged", "--slots", "2", "--stats", "--record-limit", str(32 << 20),
               "--storage-bytes", str(64 << 20), "--page-bytes", str(page), "--ram-bytes", str(cap)]
    if cert["boundary"] != "suffix":
        options += ["--boundary", cert["boundary"]]
    return options


def digest_ids(digest, tag, ids):
    digest.update(tag.encode("ascii"))
    digest.update(struct.pack(f"<{len(ids)}I", *ids))


def rss(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (FileNotFoundError, ProcessLookupError):
        pass
    return None


def check_stats(stats, number, flags):
    ram = int(flags[flags.index("--ram-bytes") + 1])
    page = int(flags[flags.index("--page-bytes") + 1])
    for key in ("evictions", "worker_reads", "ring_reads", "file_hits", "ram_hits",
                "mixed_hits", "misses", "ram_bytes", "storage_bytes", "unique_pages"):
        require(integer(stats[key]), "invalid counter: " + key)
    require(stats["requests"] == number and
            stats["file_hits"] + stats["mixed_hits"] + stats["ram_hits"] + stats["misses"] == number,
            "request count drift")
    require(0 < stats["checkpoints"] <= 2 and 0 < stats["unique_pages"] <= stats["references"],
            "invalid checkpoint count")
    require(0 <= stats["ram_bytes"] <= stats["ram_limit"] == ram and
            stats["ram_bytes"] % page == 0 and
            0 < stats["storage_bytes"] == page * stats["unique_pages"] and
            stats["storage_bytes"] <= stats["storage_limit"] == 64 << 20,
            "cache over budget")
    require(stats["rejected"] == 0 and stats["device_errors"] == 0, "unexpected damaged state")


def session(binary, model, work, cert, oracle, tags, flags):
    command = [str(binary), str(model), str(work), str(cert["steps"]), "pressure", *flags]
    digest = hashlib.sha256()
    samples, resident = [], []
    start = time.monotonic()
    with tempfile.TemporaryFile() as prompts:
        prompts.write("".join(TEXT[tag] + "\n" for tag in tags).encode())
        prompts.seek(0)
        with subprocess.Popen(command, stdin=prompts, stdout=subprocess.PIPE) as child:
            timer = threading.Timer(max(180, 25 * len(tags)), child.kill)
            timer.start()
            try:
                for i, tag in enumerate(tags, 1):
                    line = child.stdout.readline(1 << 20)
                    require(line.endswith(b"\n"), f"runner stopped at {i} {tag}")
                    row = json.loads(line)
                    check_response(row, f"{i} {tag}", cert["steps"], oracle[tag])
                    require(row["boundary"] == cert["boundary"], "boundary changed")
                    require(bool(row["saved_bytes"]) == (row["reused"] < row["target"]),
                            "missed checkpoint write")
                    check_stats(row["cache"], i, flags)
                    digest_ids(digest, tag, row["ids"])
                    samples.append([row[k] for k in FIELDS])
                    if i % 4 == 0:
                        size = rss(child.pid)
                        if size:
                            resident.append([i, size])
                require(not child.stdout.read(1) and child.wait() == 0, "bad runner exit")
            finally:
                timer.cancel()
                if child.poll() is None:
                    child.kill()
    snapshot = read_snapshot(work)
    require(snapshot["sequence"] == len(tags) and snapshot["cache"] == row["cache"] and
            snapshot["ttft_us"] == row["ttft_us"], "snapshot disagrees with last reply")
    return dict(tags=tags, flags=flags, ids_sha256=digest.hexdigest(), samples=samples,
                stats=snapshot["cache"], rss_kib=resident, extent=(work / "ctx.pages").stat().st_size,
                wall_ms=round(1000 * (time.monotonic() - start)))


def check_session(data, cert, oracle, flags, tags, first):
    require(data["tags"] == tags and data["flags"] == flags and len(data["samples"]) == len(tags),
            "incomplete session")
    require(data["samples"][0][0] == first, "incorrect first restore after restart")
    # The file arena may hold a full incoming record while the previous
    # catalog still references all its pages. The live budget is smaller.
    limit = sum(int(flags[flags.index(key) + 1]) for key in ("--storage-bytes", "--record-limit"))
    require(integer(data["extent"], 1, limit), "page file exceeded its staging allowance")
    require(integer(data["wall_ms"], 1) and
            data["wall_ms"] * 1000 + 500 + len(tags) >= sum(r[-1] for r in data["samples"]),
            "request durations exceed session wall time")
    digest = hashlib.sha256()
    counts = Counter()
    for tag, (source, hit, prefetched, ttft, total) in zip(tags, data["samples"]):
        ref = oracle[tag]
        require(source in SOURCES and integer(ttft, 1) and integer(total, ttft + 1) and
                integer(hit, 0, ref["target"]) and integer(prefetched, 0, ref["target"]) and
                (source == "cold") == (hit == 0), "bad pressure sample")
        if cert["boundary"] == "prompt":
            require(hit in (0, ref["target"]), "partial resume from full logits")
        if cert["boundary"] == "chunk32":
            require(hit % 32 == 0, "unaligned chunk restore")
        if prefetched:
            require("--lookahead" in flags and 0 < prefetched <= ref["target"], "bad prefetch")
        digest_ids(digest, tag, ref["ids"])
        counts[source] += 1
    require(digest.hexdigest() == data["ids_sha256"], "different generated stream")
    check_stats(data["stats"], len(tags), flags)
    s = data["stats"]
    require(s["evictions"] > 0 and counts["cold"] == s["misses"] and
            all(counts[k] == s[k + "_hits"] for k in SOURCES[1:]) and
            sum(r[1] for r in data["samples"]) == s["reused_tokens"],
            "churn or accounting check failed")


def load_cert(name, folder):
    cert = json.loads((folder / (name + ".json")).read_text())
    verify(cert)
    return cert


def controls(cert, extra):
    off = cert["runs"]["off"]
    check_response(extra, "cache-off D", cert["steps"])
    require(extra["source"] == "off" and extra["reused"] == extra["saved_bytes"] == 0 and
            extra["boundary"] == cert["boundary"], "wrong D control")
    return {"A": off[0], "B": off[1], "X": off[3], "D": extra}


def runs(index, cert, short):
    phase, model_no = divmod(index, len(PROFILES))
    length = 16 if short else LENGTHS[model_no]
    flags = settings(phase + model_no, cert)
    for part in range(2):
        extra = ["--lookahead"] if (phase + part) % 2 else []
        yield flags + extra, trace(2 * index + part, length), ("cold", "file")[part]


def check_block(block, index, doc, cert):
    name = PROFILES[index % len(PROFILES)]
    oracle = controls(cert, doc["control"][name])
    require(block["name"] == name and block["index"] == index and len(block["sessions"]) == 2,
            "missing restart pair")
    for session_data, args in zip(block["sessions"], runs(index, cert, doc["short"])):
        check_session(session_data, cert, oracle, *args)
    return oracle


def request_us(blocks):
    return sum(row[-1] for b in blocks for group in b["sessions"] for row in group["samples"])


def check_duration(doc, seconds, request_seconds, full_grid):
    require(0 <= seconds * 1000 <= doc["wall_ms"], "insufficient elapsed time")
    require(0 <= request_seconds * 1_000_000 <= request_us(doc["blocks"]),
            "insufficient time inside requests")
    if full_grid:
        for name in PROFILES:
            flags = {tuple(s["flags"]) for block in doc["blocks"] if block["name"] == name
                     for s in block["sessions"]}
            require(len(flags) == 2 * GRID // len(PROFILES), f"{name}: incomplete layout grid")


def check_segments(doc):
    # A pause or a container restart isn't inference time. Pair numbers and
    # cumulative elapsed time must move forward together on every extension.
    prev = elapsed = 0
    end = {"after": len(doc["blocks"]), "wall_ms": doc["wall_ms"]}
    for mark in [*doc.get("resumes", []), end]:
        count, wall = mark["after"], mark["wall_ms"]
        require(integer(count, prev + 1, end["after"]) and integer(wall, elapsed + 1, end["wall_ms"]),
                "invalid resume boundary")
        sessions = [s for b in doc["blocks"][prev:count] for s in b["sessions"]]
        require(sum(s["wall_ms"] for s in sessions) <= wall - elapsed + len(sessions),
                "segment elapsed time is shorter than its sessions")
        prev, elapsed = count, wall


def continue_from(path, fresh, folder):
    """Resume only at a fresh-store boundary. Never reuse partially written states."""
    old = json.loads(gzip.decompress(path.read_bytes()))
    for key in ("schema", "binary_sha256", "weights", "short", "seed", "prompts_sha256"):
        require(old[key] == fresh[key], f"cannot resume: different {key}")
    summarize(old, folder)
    for name in PROFILES:
        steps = fresh["control"][name]["steps"]
        check_response(old["control"][name], name + " previous D", steps, fresh["control"][name])
    return old


def collect(args):
    binary = args.binary.resolve()
    models = dict(zip(PROFILES, [*args.models, args.models[-1]]))
    certs = {name: load_cert(name, args.receipts) for name in PROFILES}
    binary_digest = sha256(binary)
    hashes = {m: sha256(m) for m in set(models.values())}
    doc = dict(schema=SCHEMA, fields=FIELDS, binary_sha256=binary_digest, short=args.short,
               seed="sequential", prompts_sha256=hashlib.sha256(json.dumps(TEXT, sort_keys=True).encode()).hexdigest(),
               weights={k: hashes[v] for k, v in models.items()}, control={}, blocks=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    for name, cert in certs.items():
        require(binary_digest == cert["binary_sha256"], "different pressure test binary")
        require(hashes[models[name]] == cert["model_sha256"], "different model")
        switches = [] if cert["boundary"] == "suffix" else ["--boundary", cert["boundary"]]
        result = execute(binary, models[name], "-", cert["steps"], "ABXD", switches,
                         scope="pressure", prompts=TEXT)
        oracle = controls(cert, result[-1])
        for tag, row in zip("ABXD", result):
            check_response(row, name + " " + tag, cert["steps"], oracle[tag])
            require(row["source"] == "off" and row["boundary"] == cert["boundary"], "bad control")
        doc["control"][name] = result[-1]
        print(f"{name}: four independent controls passed", flush=True)

    previous_ms = doc["wall_ms"] = 0
    if args.resume_from:
        doc = continue_from(args.resume_from, doc, args.receipts)
        previous_ms = doc["wall_ms"]
    index = len(doc["blocks"])
    elapsed_us = request_us(doc["blocks"])
    minimum = GRID if args.full_grid else len(PROFILES)
    if (index >= minimum and previous_ms >= args.seconds * 1000
            and elapsed_us >= args.request_seconds * 1_000_000):
        atomic_save(args.output, doc)
        return doc
    if index:
        doc.setdefault("resumes", []).append({"after": index, "wall_ms": previous_ms})
    while (index < minimum or doc["wall_ms"] < args.seconds * 1000
           or elapsed_us < args.request_seconds * 1_000_000):
        name = PROFILES[index % len(PROFILES)]
        cert = certs[name]
        block = dict(index=index, name=name, sessions=[])
        with tempfile.TemporaryDirectory(prefix="ctx-pressure-", dir=args.scratch) as folder:
            for flags, tags, _ in runs(index, cert, args.short):
                result = session(binary, models[name], Path(folder), cert,
                                 controls(cert, doc["control"][name]), tags, flags)
                block["sessions"].append(result)
        check_block(block, index, doc, cert)
        doc["blocks"].append(block)
        elapsed_us += request_us([block])
        doc["wall_ms"] = previous_ms + round(1000 * (time.monotonic() - start))
        atomic_save(args.output, doc)
        index += 1
        print(f"{index} {name} {len(tags)*2} requests, {doc['wall_ms']/1000:.1f} s elapsed, "
              f"{elapsed_us/1e6:.1f} s in requests",
              flush=True)
    return doc


def summarize(doc, folder=RECEIPTS):
    require(doc["schema"] == SCHEMA and list(doc["fields"]) == list(FIELDS) and
            doc["prompts_sha256"] == hashlib.sha256(json.dumps(TEXT, sort_keys=True).encode()).hexdigest(),
            "wrong pressure protocol")
    certs = {name: load_cert(name, folder) for name in PROFILES}
    require(all(doc["binary_sha256"] == c["binary_sha256"] for c in certs.values()),
            "different pressure test binary")
    require(type(doc["short"]) is bool and doc["seed"] == "sequential" and
            integer(doc["wall_ms"], 1), "invalid pressure configuration")
    samples = defaultdict(list)
    remaining = defaultdict(list)
    layouts = defaultdict(set)
    peaks = defaultdict(list)
    sources = Counter()
    ids = restored = evicted = reads = 0
    tokens = reused = partial = 0
    check_segments(doc)
    for i, block in enumerate(doc["blocks"]):
        name = block["name"]
        cert = certs[name]
        require(doc["weights"][name] == cert["model_sha256"], "different engine input")
        oracle = check_block(block, i, doc, cert)
        for group in block["sessions"]:
            flags = group["flags"]
            layouts[name].add((int(flags[flags.index("--page-bytes") + 1]),
                               group["stats"]["ram_limit"]))
            if group["rss_kib"]:
                peaks[name].append(max(kib for _, kib in group["rss_kib"]))
            evicted += group["stats"]["evictions"]
            reads += group["stats"]["worker_reads"] + group["stats"]["ring_reads"]
            for tag, (tier, hit, _, first, _) in zip(group["tags"], group["samples"]):
                ref = oracle[tag]
                kind = "miss" if not hit else "target" if hit == ref["target"] else "partial"
                key = (name, tier, kind)
                sources[tier] += 1
                samples[key].append(first)
                remaining[key].append(ref["prompt_tokens"] - hit)
                tokens += ref["prompt_tokens"]
                reused += hit
                partial += kind == "partial"
                ids += cert["steps"]
                if tier != "cold":
                    restored += cert["steps"]
    pairs = len(doc["blocks"])
    print(f"{pairs*2} sessions, {pairs} restarts, "
          f"{doc['wall_ms']/1000:.1f} s elapsed, {request_us(doc['blocks'])/1e6:.1f} s in requests")
    print(f"{sum(sources.values()):,} requests, {evicted:,} evictions, {reads:,} async page reads")
    print(f"{ids:,} matching IDs, {restored:,} after restoration, {dict(sources)}")
    print(f"Reused {reused:,}/{tokens:,} prompt tokens ({reused/tokens:.2%}); "
          f"{partial:,} hits below the target boundary")
    for name, values in peaks.items():
        print(f"{name}: {len(layouts[name])}/16 page and RAM combinations; "
              f"sampled RSS peak {max(values):,} KiB, including model and engine")
    print("| Profile | Source | Coverage | Requests | Tokens left | p50 ms | p95 ms | p99 ms |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for key, first in sorted(samples.items()):
        first.sort()
        ms = [first[math.ceil(q * len(first))-1]/1000 for q in (0.5, 0.95, 0.99)]
        lo, hi = min(remaining[key]), max(remaining[key])
        span = str(lo) if lo == hi else f"{lo} to {hi}"
        print("| " + " | ".join(key) + f" | {len(first):,} | {span} | " +
              " | ".join(f"{x:,.3f}" for x in ms) + " |")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="gzip JSON; omit --binary for offline verification")
    p.add_argument("--binary", type=Path)
    p.add_argument("--receipts", type=Path, default=RECEIPTS)
    p.add_argument("--scratch", type=Path, help="existing directory for disposable pressure stores")
    p.add_argument("--models", type=Path, nargs=3, metavar=("STORIES", "MAMBA", "QWEN"))
    p.add_argument("--seconds", type=int, default=0,
                   help="minimum run duration. Always complete at least one rotation.")
    p.add_argument("--short", action="store_true", help="16 requests per process")
    p.add_argument("--resume-from", type=Path, help="verify and extend a separate prior result")
    p.add_argument("--full-grid", action="store_true", help="cover all 16 layouts per profile")
    p.add_argument("--request-seconds", type=int, default=0,
                   help="minimum sum of request times, excluding startup and gaps")
    args = p.parse_args()
    if args.binary or args.models:
        if (not (args.binary and args.models) or args.output.exists() or
                min(args.seconds, args.request_seconds) < 0):
            p.error("supply a binary, three GGUFs and an unused output path")
        doc = collect(args)
    else:
        if args.resume_from or args.short or args.scratch:
            p.error("collection options need --binary and --models")
        doc = json.loads(gzip.decompress(args.output.read_bytes()))
    summarize(doc, args.receipts)
    check_duration(doc, args.seconds, args.request_seconds, args.full_grid)


if __name__ == "__main__":
    main()
