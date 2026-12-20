#!/usr/bin/env bash
# Run inside the Linux CUDA devel container, with the working directory outside the source tree.
set -euo pipefail
src=$(cd "$(dirname "$0")/../.." && pwd)
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
apt-get -qq install -y git build-essential cmake ninja-build nasm liburing-dev libssl-dev \
    aria2 python3 python3-venv python3-pip libcurl4-openssl-dev sysstat
python3 -m venv venv
venv/bin/pip -q install regex
clone() {
    local dir=$1 url=$2 rev=$3
    if [[ ! -e $dir/.git ]]; then
        git init -q "$dir"
        git -C "$dir" fetch -q --depth 1 "https://github.com/$url.git" "$rev"
        git -C "$dir" checkout -q --detach FETCH_HEAD
    fi
    test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
    git -C "$dir" diff --exit-code HEAD
}
clone maya mw00/project-maya e625ac9a3438a1bc647d616028f574f738eb926e
clone llama ggml-org/llama.cpp 4fd791031e645eb8627aeac5fcc720a0826fe276
clone "$src/build/strata-old" Niko1221/Strata d2f096475817d4666c364c820b0ca830f751cfc5
make -C "$src" all
cmake -S maya -B stock -G Ninja -DCMAKE_BUILD_TYPE=Release -DMAYA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build stock --target maya-ds4 -j "${JOBS:-12}"
b="$src/benchmarks/deepseek"
bash "$src/experimental/deepseek/build.sh" maya ctx
sh "$b/llama.sh" llama llbuild
python3 "$b/strata_q5.py" "$src/build/strata-old" maya strata5
build_strata() {
    cmake -S "$1" -B "$2" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF
    cmake --build "$2" --target strata-dsv41 --parallel "${JOBS:-12}"
}
build_strata "$src/build/strata-old" "$src/build/strata-dsv41-sm89"
build_strata strata5 s5
