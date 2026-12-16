#!/bin/sh
# Run in a fresh working directory prepared with prepare.sh.
set -eu
: "${GPU:?set the PCI-sorted llm.asm GPU index}"
python3 -c 'import sys; sys.exit(not __debug__)'
test ! -e gate-int8.ok
test ! -e gate-fp16.ok
test ! -e bench-int8.ok
test ! -e bench-fp16.ok
timeout 95 python3 repro.py >final.txt
timeout 140 python3 check.py >check-final.jsonl
timeout 140 python3 warmcheck.py >warm-final.jsonl
timeout 215 python3 native_gate.py >native-final.jsonl
test -s gate.csv
test -s bench.csv
for phase in gate bench; do
    for kv in int8 fp16; do
        date -u
        timeout 570 python3 compare.py "$phase" "$kv"
    done
done
timeout 180 python3 pressure.py >pressure.out
timeout 120 python3 overlap.py >overlap.json
python3 summarize.py .
