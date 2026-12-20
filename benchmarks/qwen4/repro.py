"""Uninstrumented cold A/B/A repeat probe."""
import hashlib
import os
from gpu_parity import run
from native import prompt

cmd = ["./final.bin", "-m", "main.gguf", "--ple-gguf", "ple.gguf", "--gpu", os.environ["GPU"],
       "--no-mtp", "--kv-fp16", "--max-seq", "32768", "--prefill-chunk", "512", "--serve-abi"]
a,b = prompt("A",270),prompt("B",270)
rows = run(cmd, [a,b,a,a,a,a,a,a], 16)
for _, hit, pieces in rows:
    assert hit == 0 and len(pieces) == 16
    raw = b"".join(pieces)
    print(hashlib.sha256(raw).hexdigest()[:12], raw[:30], flush=True)
assert all(rows[0] == row for row in rows[2:])
