"""Generate a single shared token stream; use the pinned IQ4 GGUF tokenizer."""
import hashlib
import subprocess
from pathlib import Path


def ids(text):
    raw = subprocess.check_output(["./qwen35", "-m", "main.gguf", "--ple-gguf", "ple.gguf",
                                   "--raw", "--tokenize", "-p", text])
    return [int(x) for x in raw.splitlines() if x.isdigit()]


def line(n):
    tokens = prefix + body[:n-len(prefix)-len(suffix)] + suffix
    assert len(tokens) == n
    return ",".join(map(str, tokens))


src = Path("/usr/lib/python3.12/asyncio/base_events.py").read_bytes()
prefix = ids(b"<|im_start|>user\nReview this Python asyncio source excerpt:\n")
body = ids(src)
suffix = ids(b"\nExplain the event loop code above in detail, including error handling, in at least 500 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
rows = [512, 1115, 4075, 16075]
for name, lengths in [("gate", rows), ("bench", [512] + rows[1:] * 5)]:
    path = Path(name + ".csv")
    path.write_text("\n".join(map(line, lengths)) + "\n")
    print(name, lengths, hashlib.sha256(src).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest())
