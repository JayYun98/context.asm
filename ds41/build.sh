#!/usr/bin/env bash
set -euo pipefail
maya=${1:?path to project-maya checkout}
out=${2:?separate build directory}
rev=e625ac9a3438a1bc647d616028f574f738eb926e
here=$(cd "$(dirname "$0")" && pwd)
make -C "$here/.." build/context.o build/ds41-read.o
mkdir -p "$out"
out=$(cd "$out" && pwd)
src="$out/upstream-$rev"
if [[ ! -f $src/.ds41 ]]; then
    mkdir -p "$src"
    git -C "$maya" archive "$rev" | tar xf - -C "$src"
    mv "$src/src/ds4/ds4_store.hpp" "$src/store.orig"
    mv "$src/src/ds4/ds4_engram_io.hpp" "$src/engram.orig"
    cat >> "$src/CMakeLists.txt" <<'EOF'
target_sources(maya-ds4 PRIVATE "${CTX}/pager.cpp" "${CTX}/../build/context.o" "${CTX}/../build/ds41-read.o")
target_include_directories(maya-ds4 PRIVATE "${CTX}" "${CMAKE_SOURCE_DIR}/src/ds4")
target_link_libraries(maya-ds4 PRIVATE uring crypto)
set_target_properties(maya-ds4 PROPERTIES OUTPUT_NAME context-ds41)
EOF
    touch "$src/.ds41"
fi
python3 "$here/overlay.py" "$src"
cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
    -DCTX="$here" -DMAYA_BUILD_ID="$rev" -DCMAKE_CUDA_ARCHITECTURES="${GPU_ARCH:-89}"
cmake --build "$out" --target maya-ds4 -j "${JOBS:-12}"
