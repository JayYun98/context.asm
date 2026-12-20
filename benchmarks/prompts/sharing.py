#!/usr/bin/env python3
"""Measure stored bytes for distinct continuations of a common real prompt."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from benchmark import check_response, execute, require, sha256
from ctx_admin import estimate, migrate
from ctx_workload import A
from context_asm import Cache

COLORS = ("red", "blue", "black", "white")
PROMPTS = {word: A + " the " + word + " dog" for word in COLORS}
PAGES = (65536, 4096, 262144)
STEPS = 64
SCHEMA = "context.asm/shared-prompts/1"


def state_sizes(directory, page):
    with Cache.inspect(directory) as reader:
        distinct = set()
        records = {}
        separate, logical, refs = 0, 0, 0
        for ids, n in reader.entries():
            hit = reader.match(ids, exact=True)
            require(hit is not None and hit.tier == "file", "invalid offline checkpoint")
            data = hit.payload
            logical += n
            refs += (n + page - 1) // page
            pages = {data[i:i+page] for i in range(0, n, page)}
            distinct.update(pages)
            separate += len(pages)
            records[hashlib.sha256(data).hexdigest()] = n
        metrics = reader.metrics()
        require(metrics["unique_pages"] == len(distinct) and metrics["references"] == refs and
                metrics["storage_bytes"] == len(distinct) * page, "page accounting mismatch")
        return dict(page_bytes=page, records=records, logical_bytes=logical, references=refs,
                    separately_unique=separate, unique_pages=len(distinct),
                    storage_bytes=metrics["storage_bytes"],
                    index_bytes=(directory / "ctx.index").stat().st_size)

def measure(binary, model):
    def run(directory, *flags):
        return execute(binary, model, directory, STEPS, COLORS, flags,
                       scope="branch-measurement", prompts=PROMPTS)

    doc = dict(schema=SCHEMA, binary_sha256=sha256(binary), model_sha256=sha256(model),
               model=model.name, prompts=PROMPTS, off=run("-"), stores=[])
    with tempfile.TemporaryDirectory(prefix="ctx-shared-") as folder:
        original = Path(folder) / str(PAGES[0])
        doc["captures"] = run(original, "--paged")
        doc["estimate"] = estimate(original, PAGES)
        for page in PAGES:
            target = Path(folder) / str(page)
            if target != original:
                migrate(original, target, "paged", slots=8, record_limit=128 << 20,
                        storage_bytes=512 << 20, page_bytes=page)
            sizes = state_sizes(target, page)
            sizes["restart"] = run(target, "--paged", "--page-bytes", str(page), "--ram-bytes", "0")
            doc["stores"].append(sizes)
    return doc


def check(doc):
    require(doc.get("schema") == SCHEMA and doc["prompts"] == PROMPTS, "wrong prompt set")
    require([r["page_bytes"] for r in doc["stores"]] == list(PAGES), "missing page geometry")
    require(len(doc["off"]) == len(doc["captures"]) == len(COLORS), "missing baseline or capture")
    require(len({r["prompt_tokens"] for r in doc["off"]}) == 1, "unequal token lengths")
    for tag, off, cold in zip(COLORS, doc["off"], doc["captures"]):
        check_response(off, tag, STEPS)
        check_response(cold, tag, STEPS, off)
        require(off["source"] == "off" and cold["source"] == "cold" and
                not cold["reused"] and cold["saved_bytes"] > 0, "not four independent states")
    predicted = {r["page_bytes"]: r for r in doc["estimate"]["candidates"]}
    for entry in doc["stores"]:
        page = entry["page_bytes"]
        states = entry["records"]
        require(states == doc["stores"][0]["records"] and len(states) == len(COLORS) and
                sorted(states.values()) == sorted(r["saved_bytes"] for r in doc["captures"]),
                "full payload changed")
        require(len(entry["restart"]) == len(COLORS), "incomplete restart")
        for tag, ref, cold, row in zip(COLORS, doc["off"], doc["captures"], entry["restart"]):
            check_response(row, tag, STEPS, ref)
            require(row["source"] == "file" and row["reused"] == ref["target"] and
                    not row["saved_bytes"] and row["restored_bytes"] == cold["saved_bytes"] and
                    row["cache"]["ram_limit"] == 0, "missing file hit")
        require(sum(states.values()) == entry["logical_bytes"] and
                sum((n + page - 1) // page for n in states.values()) == entry["references"] and
                0 < entry["unique_pages"] <= entry["separately_unique"] <= entry["references"] and
                entry["storage_bytes"] == page * entry["unique_pages"], "invalid byte counts")
        physical = entry["storage_bytes"] + entry["index_bytes"]
        shared = entry["separately_unique"] - entry["unique_pages"]
        require(all(predicted[page][key] == entry[key] for key in
                    ("references", "unique_pages", "storage_bytes", "index_bytes")) and
                predicted[page]["cross_key_pages"] == shared, "page-size estimate differs from files")
        reduction = 100 * (1 - physical / entry["logical_bytes"])
        print(f"{doc['model']:30} {page // 1024:3} KiB   {shared:5} cross-key pages saved   "
              f"{physical:,} B incl. index / {entry['logical_bytes']:,} B payload  {reduction:+.2f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    if args.binary or args.model:
        if not (args.binary and args.model) or args.report.exists():
            p.error("supply a binary, a model and a new report path")
        doc = measure(args.binary.resolve(), args.model.resolve())
        check(doc)
        with args.report.open("x") as out:
            out.write(json.dumps(doc, separators=(",", ":")) + "\n")
    else:
        check(json.loads(args.report.read_text()))


if __name__ == "__main__":
    main()
