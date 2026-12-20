#!/usr/bin/env python3
"""Attribute first-token latency in a separate, instrumented adapter build."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from benchmark import check_response, require, sha256, verify
from ctx_workload import A

KEYS = ("clear", "restore", "serialize", "hash", "read", "publish")
SCHEMA = "context.asm/latency-probe/1"


def collect(cert, binary, model):
    require(sha256(model) == cert["model_sha256"], "use the certified GGUF")
    doc = dict(schema=SCHEMA, binary_sha256=sha256(binary), model_sha256=cert["model_sha256"],
               boundary=cert["boundary"], rows=[])
    flags = [] if cert["boundary"] == "suffix" else ["--boundary", cert["boundary"]]
    with tempfile.TemporaryDirectory(prefix="ctx-probe-") as path:
        for ram in (0, 128 << 20):
            argv = [str(binary), str(model), path, str(cert["steps"]), "ctx-probe",
                    "--paged", "--ram-bytes", str(ram), *flags]
            proc = subprocess.run(argv, input=(A + "\n") * 2, text=True,
                                  capture_output=True, timeout=900)
            if proc.returncode:
                raise ValueError(proc.stderr[-1000:])
            rows = list(map(json.loads, proc.stdout.splitlines()))
            probes = [json.loads(s.removeprefix("ctx-probe ")) for s in proc.stderr.splitlines()
                      if s.startswith("ctx-probe ")]
            require(len(rows) == len(probes) == 2, "missing instrumentation")
            for row, times in zip(rows, probes):
                doc["rows"].append(dict(row=row, timings=times))
    return doc


def summarize(cert, doc):
    verify(cert)
    require(doc["schema"] == SCHEMA and doc["model_sha256"] == cert["model_sha256"]
            and doc["boundary"] == cert["boundary"] and len(doc["rows"]) == 4, "wrong diagnostic run")
    print(f"{cert['model']} ({cert['boundary']}), ms, one sample per row")
    print("Source     TTFT   prefill   clear  restore serialize    hash    read publish   other")
    labels = ("cold", "file", "reopen", "ram")
    for item, label in zip(doc["rows"], labels):
        row, timings = item["row"], item["timings"]
        check_response(row, label, cert["steps"], cert["runs"]["off"][0])
        source = "file" if label == "reopen" else label
        require(row["source"] == source and row["boundary"] == cert["boundary"], "wrong tier or profile")
        token_calls = cert["steps"] - 1
        calls = timings["process_ns"]
        require(token_calls <= len(calls) <= token_calls + 2 and all(t > 0 for t in calls),
                "invalid number of llama_process calls")
        prefill = sum(calls[:-token_calls])
        values = [timings[k + "_ns"] for k in KEYS]
        require(all(type(t) is int and t >= 0 for t in values), "invalid diagnostic counters")
        require((prefill > 0) == (row["prefill_tokens"] > 0) and
                (timings["restore_ns"] > 0) == bool(row["reused"]) and
                (timings["serialize_ns"] > 0) == (source == "cold") and
                (timings["publish_ns"] > 0) == (source == "cold") and
                (timings["read_ns"] > 0) == (source == "file") and
                (timings["hash_ns"] > 0) == (source != "ram"), "missing timed region")
        ttft = row["ttft_us"] * 1000
        other = ttft - prefill - sum(values)
        require(other >= -1000, "overlapping clock regions")
        print(f"{label:7}" + "".join(f"{x/1e6:8.2f}" for x in [ttft, prefill, *values, other]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("certificate", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--model", type=Path)
    args = p.parse_args()
    cert = json.loads(args.certificate.read_text())
    if args.binary or args.model:
        if not (args.binary and args.model) or args.report.exists():
            p.error("supply a probe binary, a model and a new report path")
        doc = collect(cert, args.binary.resolve(), args.model.resolve())
        summarize(cert, doc)
        with args.report.open("x") as out:
            out.write(json.dumps(doc, separators=(",", ":")) + "\n")
    else:
        summarize(cert, json.loads(args.report.read_text()))
