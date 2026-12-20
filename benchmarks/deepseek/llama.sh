#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo "usage: $0 llama_source build_dir" >&2
    exit 2
fi

src=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
project="$out/llama-ds41-project"
mkdir -p "$project"
cat > "$project/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.18)
project(llama_ds41 LANGUAGES C CXX)
add_subdirectory("${LLAMA_SOURCE}" llama EXCLUDE_FROM_ALL)
add_executable(llama-ds41 "${BENCH_SOURCE}")
target_compile_features(llama-ds41 PRIVATE cxx_std_17)
target_link_libraries(llama-ds41 PRIVATE llama)
EOF

cmake -S "$project" -B "$project/build" \
    -DLLAMA_SOURCE="$src" -DBENCH_SOURCE="$here/llama_driver.cpp" \
    -DCMAKE_RUNTIME_OUTPUT_DIRECTORY_RELEASE="$out" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$project/build" --config Release --target llama-ds41 \
    --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
