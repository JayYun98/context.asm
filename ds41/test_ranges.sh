#!/usr/bin/env bash
# CPU-only integration with Maya's real ExpertStore and EgReader.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
maya=$(cd "${1:?pinned Maya checkout}" && pwd)
mkdir -p "${2:?isolated build directory}"
out=$(cd "$2" && pwd)
export TMPDIR="$out"
src=$(mktemp -d "$out/maya.XXXXXXXX")
ds="$src/src/ds4"
mkdir -p "$ds"
cp "$maya"/src/ds4/{ds4_store.hpp,ds4_os.hpp,ds4_engram_io.hpp,ds4_model.cu} "$ds"
python3 -B "$here/overlay.py" "$src"
nasm -Wall -Werror -f elf64 "$here/read.asm" -o "$out/ds41-read.o"
flags=(-O2 -std=c++20 -pthread -DCTX_DS41_NO_URING -I"$ds" -I"$here")
obj=("$here/pager.cpp" "$out/ds41-read.o")
g++ "${flags[@]}" "$maya/tests/ds4_store_test.cpp" "${obj[@]}" -o "$out/store-local"
timeout 90 "$out/store-local" "$src"
g++ "${flags[@]}" -DCTX_DS41_RANGES "$here/test_ranges.cpp" "$here/range_guard.cpp" \
    "${obj[@]}" -o "$out/store-range"
python3 -B "$here/test_ranges.py" "$maya" "$out/store-range"
