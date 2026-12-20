"""Run the named-session trial in independent llama.cpp processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bindings/python"))
from context_asm.decode import generate
from context_asm.sessions import Sessions

PROMPT = "Once upon a time, in a village by the sea, a child found an old brass compass."
PROFILES = {"greedy": {}, "seeded": {"temperature": 0.95, "seed": 321, "repeat": 1.08}}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def invoke(directory, binary, model, name, n, **options):
    def cpu():
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        return usage.ru_stime + usage.ru_utime

    before = cpu()
    row = generate(directory, name, model, steps=n, binary=binary, timings=True, **options)
    row["engine_cpu_us"] = round((cpu() - before) * 1e6)
    del row["text"]
    return row


def trial(binary, model, profile, iteration, n, cut, window):
    with tempfile.TemporaryDirectory() as root:
        store = Sessions(root)
        options = dict(prompt=PROMPT, context=window, **PROFILES[profile])

        def call(name, count, **kw):
            return invoke(store, binary, model, name, count, **kw)

        def split():
            left = call("job", cut, **options)
            return left, call("job", n - cut)

        if iteration % 2:
            left, right = split()
            control = call("off", n, save=False, **options)
        else:
            control = call("off", n, save=False, **options)
            left, right = split()
        if store.read("job").meta["generated"] != control["ids"]:
            raise RuntimeError("final durable history differs from the uninterrupted control")
        return {"model": model.name, "profile": profile, "iteration": iteration,
                "steps": n, "cut": cut, "window": window,
                "control": control, "left": left, "right": right}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("models", nargs="+", type=Path)
    p.add_argument("--binary", type=Path, default=Path("build/ctx-llama"))
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--cut", type=int, default=53)
    p.add_argument("--window", type=int, default=512)
    p.add_argument("--profile", choices=PROFILES)
    args = p.parse_args()
    if not 0 < args.cut < args.steps - 1 or args.rounds < 1:
        p.error("require positive rounds and at least two tokens after the cut")
    binary = args.binary.resolve()
    profiles = [args.profile] if args.profile else list(PROFILES)
    with args.output.open("x") as f:
        meta = dict(prompt=PROMPT, binary=sha(binary), recipes=PROFILES,
                    models={m.name: sha(m) for m in args.models},
                    platform=platform.platform(), load=os.getloadavg(), rounds=args.rounds)
        print(json.dumps(meta), file=f, flush=True)
        for model in args.models:
            for profile in profiles:
                for i in range(args.rounds):
                    row = trial(binary, model, profile, i, args.steps, args.cut, args.window)
                    print(json.dumps(row, separators=(",", ":")), file=f, flush=True)
                    ref, a, b = row["control"], row["left"], row["right"]
                    if ref["ids"] != a["ids"] + b["ids"] or b["restored"] != a["prompt_tokens"] + args.cut - 1:
                        raise RuntimeError("missing restoration or generation diverged; inspect raw trace")
                    print(model.name, profile, i, b["restored"], len(ref["ids"]), "matched",
                          round(b["decode_tps"], 2), flush=True)


if __name__ == "__main__":
    main()
