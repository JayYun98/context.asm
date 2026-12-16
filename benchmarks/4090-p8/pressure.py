"""Force a real KV loan with a smaller reserve. Only compare outputs, not speed."""
import re
import subprocess
from pathlib import Path

name = Path("pressure.log")
prompts = Path("gate.csv").read_text().splitlines()
Path("pressure.csv").write_text("\n".join(prompts + [prompts[1]]) + "\n")
args = ["out/context-q4", "--model", "ultra.strata", "--ple-gguf", "ple8.gguf", "--device", "0",
        "--max-ctx", "32768", "--kv", "fp16", "--chunk", "4096", "--vram-reserve", "1024",
        "--prompts", "pressure.csv", "--gen", "100"]
print(args, flush=True)
with name.open("w") as out:
    subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, check=True)


def ids(p):
    return [r.split()[6:] for r in p.read_text().splitlines() if r.startswith("row ")]


rows = ids(name)
assert len(rows) == 5 and all(len(row) == 100 for row in rows)
assert rows[:-1] == ids(Path("gate-fp16-strata-reference.log"))
assert rows[-1] == rows[1]
lent, returned = map(int, re.search(r"lent=(\d+) returned=(\d+)", name.read_text()).groups())
assert lent == returned and lent > 0
print("matched 400 reference IDs and 100 post-return IDs; chunks lent and returned:", lent)
