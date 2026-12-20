#!/bin/sh
# Run from the repository root. Prepare a fresh directory outside the source tree.
set -eu
d=${1:?scratch path}
make -s benchmark-data
mkdir "$d"
cp benchmarks/4090-p8/*.py benchmarks/4090-p8/run.sh benchmarks/4090-p8/fetch.sh "$d/"
cp build/recorded/4090-p8/results/gate.csv build/recorded/4090-p8/results/bench.csv "$d/"
base=benchmarks/2026-12-15-4090
cp tests/gpu_parity.py "$base/native.py" "$base/check.py" "$base/warmcheck.py" "$d/"
cp llm-asm/build/disk/qwen35 "$d/final.bin"
repo=$PWD
cd "$d"
eng="$repo/llm-asm/build/upstream/00-engine/kernels/sm86/qwen35-moe"
obj="$eng/build-disk"
python3 trace.py "$eng"
nasm -Werror -f elf64 -DQ4_DISK -I./ -I"$repo/llm-asm/" -I"$eng/" -I"$obj/" \
  -I"$eng/../../../runtime/http-server/" -I"$eng/../dense/" -I"$eng/../../../../shared/" \
  "$eng/main.asm" -o trace.o
ld -static -nostdlib -z noexecstack -o q4trace trace.o "$obj/kernels.o" "$obj/nvrm.o" \
  "$obj/math.o" "$obj/syscalls.o" "$obj/tokenizer.o" "$obj/pretok.o" "$repo/build/context.o"
