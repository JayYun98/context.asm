#!/usr/bin/env python3
"""Repack real llama.cpp states as one generation, then verify cold/restore parity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from context_asm import Cache
from ctx_workload import A, B, EXT, EXT_B, STEPS
from replay import check

CASES = (A, B, EXT, EXT_B)


def generate(args, directory):
    command = [args.binary, args.model, str(directory), str(STEPS), "paged", "--boundary", "prompt"]
    if directory != "-":
        command.extend(["--paged", "--ram-bytes", "0", "--slots", str(len(CASES))])
    proc = subprocess.run(command, input="\n".join(CASES) + "\n", text=True,
                          stdout=subprocess.PIPE, timeout=240, check=True)
    rows = list(map(json.loads, proc.stdout.splitlines()))
    check(len(rows) == len(CASES), "wrong number of replies")
    return rows


def run(args):
    with TemporaryDirectory(dir=args.tmp) as tmp:
        source, target = Path(tmp) / "source", Path(tmp) / "group"
        controls = generate(args, "-")
        cold = generate(args, source)
        with Cache.inspect(source) as reader:
            records = [(key, reader.match(key, exact=True).payload) for key, _ in reader.entries()]
            check(len(records) == len(CASES), "missing cold capture")
            with Cache(reader.domain, target, reader.config) as writer:
                writer.put_many(records)
        with Cache.inspect(target) as reader:
            check(reader.generation == 1, "expected exactly one group publication")
            for key, payload in records:
                check(reader.match(key, exact=True).payload == payload, "repacked state differs")
        restored = generate(args, target)
        for i, (ref, saved, hit) in enumerate(zip(controls, cold, restored)):
            check(ref["source"] == "off" and saved["source"] == "cold", "not a cold control")
            check(saved["disk_status"] == hit["disk_status"] == 0, "cache I/O error")
            check(hit["source"] == "file" and hit["restored_bytes"] == saved["saved_bytes"] > 0,
                  "file restore failed")
            check(hit["reused"] == hit["prompt_tokens"] == ref["prompt_tokens"]
                  and hit["prefill_tokens"] == 0, "partial restore")
            check(ref["ids"] == saved["ids"] == hit["ids"] and len(ref["ids"]) == STEPS,
                  "generated sequence differs")
            print(json.dumps(dict(prompt=i, reused=hit["reused"], bytes=hit["restored_bytes"],
                                  ids=hit["ids"], source=hit["source"])))
        print(json.dumps(dict(model_sha256=sha256(Path(args.model).read_bytes()).hexdigest(),
                              verified_ids=STEPS * len(CASES), generation=1,
                              restored_tokens=sum(row["reused"] for row in restored))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("binary", "model", "tmp"):
        ap.add_argument("--" + flag, required=True)
    run(ap.parse_args())
