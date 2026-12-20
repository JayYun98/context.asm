"""Verify GPU decode and host sampler continuation through the native session store."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings/python"))
from context_asm.sessions import Checkpoint, Sessions

PROMPT = "Once upon a time, in a village by the sea, a child found an old brass compass."


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def roundtrip(item):
    with tempfile.TemporaryDirectory() as directory:
        Sessions(directory).save("gpu", item)
        return Sessions(directory).read("gpu")


def invoke(binary, model, recipe, n, item=None):
    req = dict(steps=n, recipe=recipe)
    if item is None:
        req.update(prompt=PROMPT)
        previous = []
    else:
        req.update(meta=item.meta, state_bytes=len(item.state))
        previous = item.meta["generated"]
    data = json.dumps(req).encode() + b"\n" + (item.state if item else b"")
    data += b"next\n" * (n - 1) + b"suspend\n"
    proc = subprocess.run([binary, "--session-engine", model], input=data,
                          stdout=subprocess.PIPE, check=True, timeout=300)
    *events, header, state = proc.stdout.split(b"\n", n + 1)
    rows = list(map(json.loads, events))
    header = json.loads(header)
    meta = header["meta"]
    ids = [r["id"] for r in rows]
    require(len(rows) == n and len(state) == header["state_bytes"] > 0, "incomplete capture")
    device = rows[0]["gpu"]
    require(device and all(r["gpu"] == device for r in rows), "GPU observation missing")
    expected = rows[0]["prompt_tokens"] + len(previous) - 1 if previous else 0
    require(rows[0]["restored"] == expected, "wrong restore boundary")
    require(meta["generated"] == previous + ids and meta["recipe"] == recipe, "wrong saved history")
    return device, Checkpoint(state, meta)


def check(args):
    recipe = dict(ctx=args.steps + 512, seed=321, temperature=0.95, top_k=40,
                  repeat=1.08, grammar="")
    device, control = invoke(args.binary, args.model, recipe, args.steps)
    first_device, first = invoke(args.binary, args.model, recipe, args.cut)
    if args.container:
        cmd = ["docker", "exec", "-i", "-w", args.repo, args.container, "python3", "-B",
               "tests/gpu_resume.py", "--roundtrip"]
        out = subprocess.run(cmd, input=first.pack(), stdout=subprocess.PIPE, check=True, timeout=180)
        saved = Checkpoint.unpack(out.stdout)
    else:
        saved = roundtrip(first)
    require(saved == first, "session changed on disk")
    n = args.steps - args.cut
    resumed_device, final = invoke(args.binary, args.model, recipe, n, saved)
    require(device == first_device == resumed_device, "device changed")
    require(control.meta["generated"] == final.meta["generated"], "generated IDs diverged")
    require(control.meta["rng"] == final.meta["rng"] != saved.meta["rng"], "RNG mismatch")
    altered = Checkpoint(saved.state, dict(saved.meta, rng=control.meta["rng"]))
    _, wrong = invoke(args.binary, args.model, recipe, n, altered)
    require(wrong.meta["generated"] != control.meta["generated"], "RNG control did not diverge")
    print(json.dumps(dict(device=device, model=args.model.name, matched=args.steps, resumed=n,
                          checkpoint_bytes=len(saved.pack()), sampler="host mt19937", rng_equal=True,
                          changed_rng_diverged=True, ids_sha256=hashlib.sha256(
                              json.dumps(final.meta["generated"]).encode()).hexdigest())))


if __name__ == "__main__":
    if sys.argv[1:] == ["--roundtrip"]:
        item = Checkpoint.unpack(sys.stdin.buffer.read())
        sys.stdout.buffer.write(roundtrip(item).pack())
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("model", type=Path)
        parser.add_argument("--binary", type=Path, default=ROOT / "build/ctx-llama-gpu")
        parser.add_argument("--steps", type=int, default=128)
        parser.add_argument("--cut", type=int, default=53)
        parser.add_argument("--container", help="Linux amd64 container with the native page library")
        parser.add_argument("--repo", default="/work/repo")
        args = parser.parse_args()
        if not 1 <= args.cut < args.steps <= 130560:
            parser.error("require 1 <= cut < steps <= 130560")
        check(args)
