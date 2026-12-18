"""context.asm engine contract: replay inputs, independent oracle, exact acceptance."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import re
import socket
import struct
import subprocess
import tempfile

from ctx_workload import PROMPTS
from ctx_admin import migrate

PROTOCOL = "context.asm/engine-replay/1"
SCHEDULE = {
    "off":          ("ABAX", ("off", "off", "off", "off")),
    "v1":           ("ABAA", ("cold", "cold", "file", "ram")),
    "paged":        ("ABAAX", ("cold", "cold", "ram", "ram", "ram")),
    "restart":      ("A", ("file",)),
    "extension_restart": ("X", ("file",)),
    "file_only":    ("AA", ("file", "file")),
    "mixed":        ("AA", ("file", "mixed")),
    "prefetch":     ("BA", ("file", "ram")),
    "peer":         ("A", ("file",)),
    "converted":    ("A", ("file",)),
    "repair":       ("AA", ("cold", "ram")),
    "after_repair": ("A", ("file",)),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prompt_digest():
    return hashlib.sha256(json.dumps(PROMPTS, sort_keys=True).encode()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def integer(x, low=0, high=2**63-1):
    return type(x) is int and low <= x <= high


def same_ids(label, got, want):
    require(isinstance(got, list) and len(got) == len(want), f"{label}: wrong output length")
    for index, (a, b) in enumerate(zip(got, want), 1):
        if not integer(a, 0, 2**32-1) or a != b:
            raise ValueError(f"{label}: generated ID {index}: expected {b}, got {a}")


def check_response(row, label, steps, reference=None, *, timing=True):
    require(isinstance(row, dict), f"{label}: expected a JSON response")
    require(isinstance(row.get("ids"), list) and len(row["ids"]) == steps and
            all(integer(n, 0, 2**32-1) for n in row["ids"]), f"{label}: bad ID stream")
    require(isinstance(row.get("text"), str), f"{label}: missing decoded text")
    for key in ("prompt_tokens", "target", "reused", "prefill_tokens", "restored_bytes",
                "saved_bytes", "disk_status"):
        require(integer(row.get(key)), f"{label}: invalid {key}")
    n = row["prompt_tokens"]
    boundary = row.get("boundary")
    require(n > 0 and boundary in ("suffix", "prompt", "chunk32"), f"{label}: missing boundary policy")
    target = n if boundary == "prompt" else ((n-1) // 32 * 32 if boundary == "chunk32" else n-1)
    require(row["target"] == target, f"{label}: wrong target")
    require(row["prompt_tokens"] == row["reused"] + row["prefill_tokens"]
            and (row["prefill_tokens"] > 0 or row.get("boundary") == "prompt"), f"{label}: incorrect prompt boundary")
    require(bool(row["restored_bytes"]) == bool(row["reused"]) and row["disk_status"] == 0,
            f"{label}: failed restore or persistence")
    if reference is not None:
        require(reference["prompt_tokens"] == row["prompt_tokens"], f"{label}: prompt changed")
        same_ids(label, row["ids"], reference["ids"])
        require(row["text"] == reference["text"], f"{label}: decoded bytes differ")
    if not timing:
        return
    for key in ("ttft_us", "lookup_us", "capture_us", "submit_us", "wait_us",
                "decode_us", "generation_us", "steps", "prefetched"):
        require(integer(row.get(key)), f"{label}: invalid {key}")
    require(row["steps"] == steps and 0 < row["ttft_us"] < row["generation_us"] and
            row["ttft_us"] + row["decode_us"] == row["generation_us"] and
            row["wait_us"] <= row["lookup_us"] and
            row["lookup_us"] + row["capture_us"] + row["submit_us"] <= row["ttft_us"],
            f"{label}: timing does not cover the full request")
    require(type(row.get("decode_tps")) in (float, int) and
            math.isclose(row["decode_tps"], (steps-1)*1e6/row["decode_us"], rel_tol=1e-6),
            f"{label}: incorrect decode denominator")

def verify(doc):
    """Revalidate saved raw evidence without loading a model or a native library."""
    require(isinstance(doc, dict) and doc.get("schema") == PROTOCOL, "unknown receipt format")
    for key in ("model_sha256", "binary_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", str(doc.get(key))) is not None, f"missing {key}")
    require(doc.get("prompts_sha256") == prompt_digest(), "different prompt set")
    steps, groups = doc.get("steps"), doc.get("runs")
    require(integer(steps, 2, 256) and isinstance(groups, dict) and set(groups) == set(SCHEDULE),
            "missing run or unsupported token count")
    boundary = doc.get("boundary")
    require(boundary in ("prompt", "suffix", "chunk32"), "unknown prefill recipe")
    oracle, counts, sizes = {}, Counter(), {}
    for mode, (order, sources) in SCHEDULE.items():
        group = groups[mode]
        totals = Counter()
        require(isinstance(group, list) and len(group) == len(order), f"{mode}: incomplete run")
        for i, (tag, row, expected) in enumerate(zip(order, group, sources)):
            label = f"{mode}[{i}] {tag}"
            check_response(row, label, steps, oracle.get(tag))
            require(row.get("boundary") == boundary, f"{label}: switched prefill recipe")
            if mode == "paged" and tag == "X" and boundary == "prompt":
                expected = "cold"
            require(row.get("source") == expected, f"{label}: expected {expected}, got {row.get('source')}")
            if mode == "off":
                require(not row["saved_bytes"], f"{label}: cache-off saved state")
                oracle.setdefault(tag, row)
            else:
                require(bool(row["saved_bytes"]) == (row["target"] > row["reused"]),
                        f"{label}: unexpected checkpoint write")
            reused = 0
            if expected not in ("off", "cold"):
                base = "A" if tag == "X" and mode == "paged" else tag
                reused = oracle[base]["target"]
                require(reused > 0, f"{label}: empty reused prefix")
                require(sizes.get(base) == row["restored_bytes"], f"{label}: restored payload changed")
            require(row["reused"] == reused, f"{label}: expected {reused} reused tokens")
            if mode != "off":
                size = row["saved_bytes"] or row["restored_bytes"]
                require(sizes.setdefault(tag, size) == size, f"{label}: checkpoint size changed")
            if mode == "paged" and tag == "X" and boundary == "chunk32":
                require(reused <= row["target"], f"{label}: invalid extension")
            require(row["prefetched"] == (reused if mode == "prefetch" and i == 1 else 0),
                    f"{label}: missed or unexpected prefetch")
            if mode not in ("off", "v1", "converted"):
                stats = row.get("cache")
                require(isinstance(stats, dict), f"{label}: no paged counters")
                for tier in ("ram", "device", "storage"):
                    used, limit = stats.get(tier + "_bytes"), stats.get(tier + "_limit")
                    require(integer(used) and integer(limit) and used <= limit, f"{label}: {tier} overflow")
                require(integer(stats.get("references"), 1) and
                        integer(stats.get("unique_pages"), 1, stats["references"]) and
                        stats.get("shared_pages") == stats["references"] - stats["unique_pages"],
                        f"{label}: impossible page counters")
                if mode == "file_only":
                    require(stats["ram_limit"] == 0, f"{label}: file-only retained RAM")
                if mode == "mixed":
                    require(stats["ram_limit"] == 65536, f"{label}: expected one RAM page")
                require(stats.get("rejected") == int(mode == "repair"), f"{label}: bad page count")
                totals["requests"] += 1
                totals["reused_tokens"] += reused
                totals["captures"] += int(bool(row["saved_bytes"]))
                totals["misses" if expected == "cold" else expected + "_hits"] += 1
                for key in ("requests", "reused_tokens", "captures", "misses",
                            "ram_hits", "file_hits", "mixed_hits", "device_hits"):
                    require(integer(stats.get(key)) and stats[key] == totals[key],
                            f"{label}: inconsistent {key} counter")
                if mode == "prefetch" and i == 1:
                    require(integer(stats.get("worker_reads"), 1) or integer(stats.get("ring_reads"), 1),
                            f"{label}: missing async read")
            counts[expected] += 1
    hits = sum(counts.values()) - counts["off"] - counts["cold"]
    return {"requests": sum(counts.values()), "sources": dict(counts), "restores": hits,
            "restored_ids": hits * steps, "generated_ids": sum(counts.values()) * steps}

def execute(binary, model, folder, steps, tags, flags=(), *, scope="ctx-contract",
            prompts=PROMPTS, timeout=900):
    """The external runner protocol is argv + one JSON response per input line."""
    cmd = [str(binary), str(model), str(folder), str(steps), scope, *flags]
    proc = subprocess.run(cmd, input="".join(prompts[tag] + "\n" for tag in tags),
                          text=True, stdout=subprocess.PIPE, timeout=timeout)
    require(proc.returncode == 0, f"runner exited with {proc.returncode}")
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    require(len(rows) == len(tags), f"runner returned {len(rows)} rows for {len(tags)} prompts")
    return rows


def send_first(source, destination, tokens):
    """Transfer one exact A checkpoint over a real TCP loopback socket."""
    from context_asm import Cache, Config
    with Cache.inspect(source) as view:
        entries = view.entries()
        ids, = [ids for ids, _ in entries if len(ids) == tokens]
        domain = view.domain

    def serve(sock):
        with Cache.inspect(source) as reader:
            return reader.serve(sock)

    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen()
        with socket.create_connection(server.getsockname()) as client:
            peer, _ = server.accept()
            with peer, ThreadPoolExecutor(max_workers=1) as pool:
                for sock in (peer, client):
                    for opt in (socket.SO_RCVTIMEO, socket.SO_SNDTIMEO):
                        sock.setsockopt(socket.SOL_SOCKET, opt, struct.pack("ll", 20, 0))
                sending = pool.submit(serve, peer)
                with Cache(domain, destination, Config(ram_bytes=128 << 20)) as receiver:
                    require(receiver.fetch(client, ids) == tokens, "TCP transfer failed")
                    receiver.flush(ids)
                require(sending.result(), "server could not find the saved prompt")

def certify(binary, model, steps, boundary, *, progress=None):
    """Start a fresh engine process for every group. No canned continuations."""
    doc = {"schema": PROTOCOL, "model": Path(model).name, "steps": steps,
           "model_sha256": sha256(model), "binary_sha256": sha256(binary),
           "prompts_sha256": prompt_digest(), "runs": {}}
    require(integer(steps, 2, 256), "steps must be in 2..256")
    with tempfile.TemporaryDirectory(prefix="ctx-cert-") as temp:
        root = Path(temp)
        primary = root / "pages"
        peer = root / "peer"

        def group(name, directory, *options):
            if progress:
                progress(name)
            tags = SCHEDULE[name][0]
            rows = execute(binary, model, directory, steps, tags, ["--boundary", boundary, *options])
            doc["runs"][name] = rows
            return rows

        control = group("off", "-")
        doc["boundary"] = control[0].get("boundary")
        require(boundary == "auto" or doc["boundary"] == boundary,
                "runner ignored the requested checkpoint boundary")
        group("v1", root / "v1")
        group("paged", primary, "--paged", "--ram-bytes", str(256 << 20))
        group("restart", primary, "--paged")
        group("extension_restart", primary, "--paged")
        group("file_only", primary, "--paged", "--ram-bytes", "0")
        group("mixed", primary, "--paged", "--ram-bytes", "65536")
        group("prefetch", primary, "--paged", "--lookahead", "--ram-bytes", str(128 << 20))
        send_first(primary, peer, control[0]["target"])
        group("peer", peer, "--paged")
        legacy = root / "converted"
        migrate(peer, legacy, "v1", slots=8, page_bytes=65536, record_limit=128 << 20,
                storage_bytes=512 << 20)
        group("converted", legacy)
        # The receiving store contains only A. Corrupt a known occupied extent.
        with (peer / "ctx.pages").open("r+b") as pages:
            first = pages.read(1)
            require(bool(first), "no checkpoint data to corrupt")
            pages.seek(0)
            pages.write(bytes([first[0] ^ 1]))
        group("repair", peer, "--paged")
        group("after_repair", peer, "--paged")
    verify(doc)
    return doc
