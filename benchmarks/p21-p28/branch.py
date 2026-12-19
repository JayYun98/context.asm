#!/usr/bin/env python3
"""Rebuild a real second prompt from changed pages, evict its parent, then restart."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from benchmark import atomic_save, check_response, execute, require, sha256
from context_asm import Cache, Config, Record
from sharing import COLORS, PROMPTS, STEPS, check as check_reference

SCHEMA = "context.asm/fork-replay/1"
PAGE = 4096


def one_record(folder):
    with Cache.inspect(folder) as reader:
        (key, _), = reader.entries()
        return reader.export(key)


def patches(old, new):
    """In production an engine can supply a dirty map. Here we compare full captures."""
    for start in range(0, len(new), PAGE):
        data = new[start:start + PAGE]
        if old[start:start + PAGE] != data:
            yield start, data


def collect(binary, model, ref):
    require(sha256(binary) == ref["binary_sha256"] and sha256(model) == ref["model_sha256"],
            "use the binary and model from the sizing run")
    base_tag, target_tag = COLORS[:2]

    def run(path, tag):
        rows = execute(binary, model, path, STEPS, [tag],
                       ["--paged", "--slots", "1", "--page-bytes", str(PAGE), "--ram-bytes", "0"],
                       scope="branch-measurement", prompts=PROMPTS)
        return rows[0]

    with tempfile.TemporaryDirectory(prefix="ctx-fork-") as tmp:
        parent, independent = Path(tmp) / "base", Path(tmp) / "full"
        captures = [run(parent, base_tag), run(independent, target_tag)]
        base = Record.decode(one_record(parent))
        reference = one_record(independent)
        target = Record.decode(reference)
        require(base.ids != target.ids and base.domain == target.domain, "not two related states")
        edits = list(patches(base.payload, target.payload))
        with Cache(base.domain, parent, Config(slots=1, page_bytes=PAGE, ram_bytes=0)) as writer:
            writer.fork(base.ids, target.ids, len(target.payload), edits)
            metrics = writer.metrics()
        result = one_record(parent)
        require(result == reference, "forked child differs from independent capture")
        return dict(schema=SCHEMA, binary_sha256=ref["binary_sha256"], model_sha256=ref["model_sha256"],
                    page_bytes=PAGE, tags=[base_tag, target_tag], captures=captures,
                    edit_count=len(edits), edit_bytes=sum(len(data) for _, data in edits),
                    metrics=metrics, full_sha256=hashlib.sha256(reference).hexdigest(),
                    fork_sha256=hashlib.sha256(result).hexdigest(), restart=run(parent, target_tag))


def check(doc, ref):
    require(doc["schema"] == SCHEMA and doc["tags"] == list(COLORS[:2]) and
            doc["binary_sha256"] == ref["binary_sha256"] and doc["model_sha256"] == ref["model_sha256"]
            and doc["page_bytes"] == PAGE and len(doc["captures"]) == 2, "wrong branch recipe")
    for tag, row, control in zip(doc["tags"], doc["captures"], ref["off"]):
        check_response(row, tag, STEPS, control)
        require(row["source"] == "cold" and row["saved_bytes"] > 0 and
                row["cache"]["checkpoints"] == 1, "missing independent capture")
    full, child = doc["captures"][1], doc["restart"]
    check_response(child, "forked child", STEPS, ref["off"][1])
    require(child["source"] == "file" and child["reused"] == full["target"]
            and child["restored_bytes"] == full["saved_bytes"] and child["saved_bytes"] == 0,
            "child did not survive a restart")
    m = doc["metrics"]
    require(m["checkpoints"] == m["forks"] == m["evictions"] == 1 and
            m["ram_limit"] == m["ram_bytes"] == m["rejected"] == 0 and
            child["cache"]["checkpoints"] == 1, "missing parent eviction")
    require(doc["fork_sha256"] == doc["full_sha256"] and len(doc["full_sha256"]) == 64 and
            m["logical_bytes"] == full["saved_bytes"], "child bytes changed")
    require(m["references"] == (m["logical_bytes"] + PAGE - 1) // PAGE and
            0 < doc["edit_count"] <= m["references"] and
            (doc["edit_count"] - 1) * PAGE < doc["edit_bytes"] <= doc["edit_count"] * PAGE and
            0 < m["written_bytes"] <= doc["edit_bytes"] <= m["logical_bytes"] and
            m["written_bytes"] <= full["cache"]["written_bytes"] <= m["logical_bytes"],
            "wrong edit accounting")
    print(f"{ref['model']}: {doc['edit_count']}/{m['references']} pages edited, "
          f"{m['written_bytes']:,} B written, {m['read_bytes']:,} B read during fork, "
          f"{full['cache']['written_bytes']:,} B for independent save; {STEPS} matching child IDs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sharing", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    ref = json.loads(args.sharing.read_bytes())
    check_reference(ref)
    if args.binary or args.model:
        if not (args.binary and args.model) or args.report.exists():
            parser.error("pass both --binary and --model, and choose an unused output path")
        doc = collect(args.binary, args.model, ref)
        check(doc, ref)
        atomic_save(args.report, doc)
    else:
        check(json.loads(gzip.decompress(args.report.read_bytes())), ref)
