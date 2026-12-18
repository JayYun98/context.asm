"""Reproduce Qwen3.5's split-prefill divergence and require full greedy streams."""
from test_restart import A, B, EXT
import json
import subprocess
import sys
import tempfile


def run(path, prompts, *flags):
    binary, model = sys.argv[1:]
    proc = subprocess.run([binary, model, path, "64", "hybrid", *flags],
                          input="\n".join(prompts) + "\n", text=True, stdout=subprocess.PIPE,
                          timeout=900, check=True)
    result = list(map(json.loads, proc.stdout.splitlines()))
    if len(result) != len(prompts) or any(len(r["ids"]) != 64 for r in result):
        raise AssertionError("incomplete hybrid output")
    return result


for mode in ("auto", "chunk32"):
    flags = [] if mode == "auto" else ["--boundary", mode]
    with tempfile.TemporaryDirectory() as folder:
        control = run("-", [B, A, EXT, A], *flags)
        if control[1]["ids"] != control[3]["ids"]:
            raise AssertionError("unstable control")
        live = run(folder, [B, A, A, EXT], "--paged", *flags)
        restarted = run(folder, [A, EXT], "--paged", *flags)
        for row, ref in zip(live + restarted, [0, 1, 1, 2, 1, 2]):
            for i, (got, want) in enumerate(zip(row["ids"], control[ref]["ids"]), 1):
                if got != want:
                    raise AssertionError((mode, row["source"], "token", i, got, want))
        n = live[1]["prompt_tokens"]
        prefix = n if mode == "auto" else (n - 1) // 32 * 32
        if live[2]["reused"] != prefix or restarted[0]["reused"] != prefix:
            raise AssertionError("missing warm or restart hit")
        if live[3]["reused"] != (0 if mode == "auto" else prefix):
            raise AssertionError("wrong extension boundary")
        print(mode, "all IDs match", [(r["source"], r["reused"]) for r in live + restarted])
