"""Time greedy requests at the process pipe. One engine owns the GPU at a time."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ENGINES = ("context", "maya", "llama", "strata-q5")
PROFILE = "maya/data/expert-profile-ds4.bin"


def command(engine, threads, cache_dir=None):
    common = ["--pack", "pack", "--gpus", "0", "--max-context", "4096", "--parallel", "1",
              "--cpu-threads", str(threads), "--mmap-experts", "on", "--expert-profile", PROFILE,
              "--profile-readonly", "--ssd-cache", "149.731564544", "--ssd-policy", "lru",
              "--vision", "off", "--dspark", "none", "--eos", "-1", "--serve"]
    if engine == "maya":
        return ["stock/maya-ds4", *common]
    if engine == "strata-q5":
        return ["s5/strata-dsv41", *common]
    if engine == "llama":
        first, = Path("weights").glob("*00001-of-00007.gguf")
        return ["llbuild/llama-ds41", str(first), str(threads)]
    return ["ctx/context-ds41", "pack", str(threads), "150", "4096"] + ([str(cache_dir)] if cache_dir else [])


def line(proc):
    text = proc.stdout.readline()
    if not text:
        raise RuntimeError(f"unexpected EOF from {proc.args[0]}: {proc.poll()}")
    words = text.split()
    if not words or words[0] == "ERR":
        raise RuntimeError(text)
    if words[0] not in ("T", "DONE"):
        print(text.rstrip(), file=sys.stderr)
    return words


def read_bytes(pid):
    with open(f"/proc/{pid}/io") as f:
        return int(next(s.split()[1] for s in f if s.startswith("read_bytes:")))


def generate(proc, engine, ids, n, cached=False):
    options = "cold=1 " if engine == "maya" else ""
    wire = f"GEN {n} {options}" + ",".join(map(str, ids)) + "\n"
    tokens = []
    before = read_bytes(proc.pid)
    start = time.perf_counter_ns()
    proc.stdin.write(wire)
    proc.stdin.flush()
    while True:
        words = line(proc)
        if words[0] == "T":
            now = time.perf_counter_ns()
            if not tokens:
                first = now
            last = now
            tokens.append(int(words[1]))
        elif words[0] == "DONE":
            break
    if len(tokens) != n or int(words[1]) != n or int(words[2]) != len(ids) or words[5] != "length":
        raise RuntimeError(f"incomplete generation {len(tokens)}/{n}: {words}")
    if int(words[6]) or int(words[7]) or (not cached and int(words[8])):
        raise RuntimeError(f"draft or unexpected reuse: {words}")
    return dict(input=ids, output=tokens, ttft_ms=(first-start)/1e6, decode_ms=(last-first)/1e6,
                tok_s=(n-1)*1e9/(last-first), reused=int(words[8]), done=words,
                read_bytes=read_bytes(proc.pid)-before)

def run(engine, args, cases, suffix="", cache=None):
    name = engine + suffix
    cmd = command(engine, args.threads, cache)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CTX_DS41_", "DS4_", "STRATA_", "MAYA_", "GGML_", "LLAMA_"))}
    env.update(CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS=str(args.threads),
               DS4_STORE_AHEAD="1", DS4_ENGRAM_CACHE_MB="256", DS4_AHEAD="1", CTX_DS41_PROFILE=PROFILE)
    with (args.out / (name+".log")).open("x") as log, (args.out / (name+".jsonl")).open("x") as raw:
        print(json.dumps(cmd), file=log, flush=True)
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, env=env, bufsize=1)
        try:
            while line(proc)[0] != "READY":
                pass
            print(name, "load", round(time.monotonic()-t0, 1), flush=True)
            suite = [("warmup", 8)] + [(k, 32) for _ in range(3) for k in ("prose", "code")]
            if cache is not None:
                suite = [("prose", 32)] * (1 if suffix == "-ssd" else 2)
            for i, (key, n) in enumerate(suite):
                row = generate(proc, engine, cases[key]["ids"], n, cache is not None)
                row.update(engine=name, case=key, trial=i)
                print(json.dumps(row), file=raw, flush=True)
                print(name, key, "reused", row["reused"], "ttft_ms %.2f tok/s %.2f" %
                      (row["ttft_ms"], row["tok_s"]), flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=120):
                raise RuntimeError("nonzero engine exit")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("engine", choices=ENGINES + ("cache",))
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    cases = json.loads(Path("prompts.json").read_text())
    if args.engine == "cache":
        cache = args.out/"checkpoints"
        cache.mkdir(mode=0o700)
        run("context", args, cases, "-ram", cache)
        for path in cache.iterdir():
            with path.open("rb") as file:
                os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        run("context", args, cases, "-ssd", cache)
    else:
        run(args.engine, args, cases)
