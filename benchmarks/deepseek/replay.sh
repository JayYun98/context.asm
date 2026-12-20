#!/bin/bash
set -euo pipefail
ulimit -c 0
export CTX_DS41_PROFILE=maya/data/expert-profile-ds4.bin
mkdir -p results
for name in live offline capture restore; do
    test ! -e "results/$name.out" && test ! -e "results/$name.log" || exit 2
done
test ! -e prefix
chmod 700 cache
args=(python3 -uB app/experimental/deepseek/ranges.py run --maya maya --manifest app/benchmarks/deepseek/1214-replay.json
 --pin b5cfe7c024dbf3cf48407e4214f86a266ee09de5e22ccd1eeb80dbaeba5fbb89 --revision d84dcdef7b153330554f89c54070152486b12b8f
 --cache cache --prefetch 2)
base='https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/resolve/{revision}/UD-Q2_K_XL'
for name in live offline capture restore; do
 src=(--offline)
 engine=(ctx/context-ds41 32 150 4096)
 n=1
 if [ "$name" = live ]; then src=(--base "$base" --resolve-once --budget 3000000000); fi
 if [ "$name" = offline ]; then n=8; fi
 if [ "$name" = capture ] || [ "$name" = restore ]; then
    mkdir -m 700 -p prefix
    engine+=(prefix)
 fi
 {
  for ((i=0;i<n;i++)); do echo 'GEN 4 0,19,13,19,31'; done
  echo QUIT
 } | "${args[@]}" "${src[@]}" "${engine[@]}" >results/"$name".out 2>results/"$name".log
 python3 -B - "$name" "$n" <<'VERIFY'
from pathlib import Path
import sys
name = sys.argv[1]
rows = Path(f"results/{name}.out").read_text().splitlines()
expected = int(sys.argv[2])
if len(rows) != 5 * expected + 1 or rows[0] != "READY 4096 stop":
    raise SystemExit("incomplete run")
for i in range(1, len(rows), 5):
    if rows[i:i+4] != ["T 20", "T 201", "T 20", "T 13"]:
        raise SystemExit("replay diverged")
    fields = rows[i+4].split()
    if fields[:3] != ["DONE", "4", "5"] or int(fields[8]) != (4 if name == "restore" else 0):
        raise SystemExit("prefix mismatch")
print(name, expected * 4, "matching IDs")
VERIFY
done
