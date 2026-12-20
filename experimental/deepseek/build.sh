#!/usr/bin/env bash
set -euo pipefail
maya=${1:?path to project-maya checkout}
out=${2:?separate build directory}
rev=e625ac9a3438a1bc647d616028f574f738eb926e
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
out=$(cd "$out" && pwd)
nasm -I "$here/../../src/" -Wall -Werror -f elf64 "$here/../../src/context.asm" -o "$out/context.o"
nasm -Wall -Werror -f elf64 "$here/read.asm" -o "$out/ds41-read.o"
src="$out/upstream-$rev"
if [[ ! -f $src/.ds41-v2 ]]; then
    mkdir -p "$src"
    git -C "$maya" archive "$rev" | tar xf - -C "$src"
    cat >> "$src/CMakeLists.txt" <<'EOF'
target_sources(maya-ds4 PRIVATE "${CTX}/pager.cpp" "${CMAKE_BINARY_DIR}/context.o" "${CMAKE_BINARY_DIR}/ds41-read.o")
if(CTX_DS41_RANGES)
    target_sources(maya-ds4 PRIVATE "${CTX}/range_guard.cpp")
    target_compile_definitions(maya-ds4 PRIVATE CTX_DS41_RANGES)
endif()
target_include_directories(maya-ds4 PRIVATE "${CTX}" "${CMAKE_SOURCE_DIR}/src/ds4")
target_link_libraries(maya-ds4 PRIVATE uring crypto)
set_target_properties(maya-ds4 PROPERTIES OUTPUT_NAME context-ds41)
EOF
    touch "$src/.ds41-v2"
fi
python3 "$here/overlay.py" "$src"
cmake -S "$src" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON \
    -DCTX="$here" -DCTX_DS41_RANGES="${CTX_DS41_RANGES:-OFF}" \
    -DMAYA_BUILD_ID="$rev" -DCMAKE_CUDA_ARCHITECTURES="${GPU_ARCH:-89}"
cmake --build "$out" --target maya-ds4 -j "${JOBS:-12}"
