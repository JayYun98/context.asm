#!/bin/sh
set -eu

mode=host-guard
verified=no
while [ "$#" -gt 0 ]; do
    case "$1" in
        --cuda) mode=cuda-serve ;;
        --verified) verified=yes ;;
        *) break ;;
    esac
    shift
done
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
    echo "usage: $0 [--cuda] [--verified] GGUF_DIR [MAYA_PACK]" >&2
    exit 1
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
src=${STRATA_SRC:-"$root/build/strata-old"}
pin=d2f096475817d4666c364c820b0ca830f751cfc5
if [ "$(git -C "$src" rev-parse HEAD)" != "$pin" ] || ! git -C "$src" diff --quiet HEAD --; then
    echo "expected clean Niko1221/Strata v0.2.13 ($pin) in $src" >&2
    exit 1
fi
model=$(cd "$1" && pwd -P)
echo "Strata $pin mode=$mode model=$model"
if [ "$verified" = no ]; then
    (cd "$model" && sha256sum -c "$here/SHA256SUMS")
else
    echo "Using prior SHA256SUMS verification"
fi

table=$(awk 'NR == 7 {print $2}' "$here/SHA256SUMS")
python3 -B - "$src/tools/dsv41" "$model/$table" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from pack_gguf import Gguf, TYPES, short

g = Gguf(Path(sys.argv[2]))
if short(g) or len(g.tensors) != 1:
    sys.exit(f"{g.path.name}: expected a complete, single-tensor Engram shard")
name, kind, shape, offset = g.tensors[0]
print(g.path.name, name, TYPES[kind][0], shape, "offset", g.data_start + offset)
if name != "per_layer_token_embd.weight" or TYPES[kind][0] != "Q5_K":
    sys.exit("unexpected original Engram tensor or type")
PY

mkdir -p "$root/build"
tmp=$(mktemp -d "$root/build/strata-probe.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
if [ "$#" = 2 ]; then
    pack=$2
    dir=$(sed -n 's/^model_dir //p' "$pack/ds4.txt")
    if ! [ "$dir" -ef "$model" ]; then
        echo "pack points to $dir, expected $model" >&2
        exit 1
    fi
else
    # The upstream packer auto-discovers sibling Engram, drafter and vision files.
    mkdir "$tmp/model"
    while read -r _ file; do
        ln -s "$model/$file" "$tmp/model/$file"
    done < "$here/SHA256SUMS"
    pack=$tmp/pack
    python3 -B "$src/tools/dsv41/pack_gguf.py" --model "$tmp/model" --out "$pack"
fi
awk '{print "file", NR-1, $2}' "$here/SHA256SUMS" > "$tmp/files"
grep '^file ' "$pack/tensors.txt" | diff -u "$tmp/files" -
awk '
    $1 == "t" && $2 ~ /\.engram\.embed\.weight$/ {
        print; rows++
        if ($3 != "Q5_K" || $4 != 6) bad=1
    }
    $1 == "t" && $2 ~ /\.engram\.embed\.scale$/ { bad=1 }
    END { if (!rows || bad) exit 1 }
' "$pack/tensors.txt" || { echo "expected original Q5_K Engram from shard 7, no separate scale" >&2; exit 1; }

if [ "$mode" = cuda-serve ]; then
    out=$root/build/strata-dsv41-sm89
    cmake -S "$src" -B "$out" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89-real \
        -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF
    cmake --build "$out" --target strata-dsv41 --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
    "$out/strata-dsv41" --version
    set -- "$out/strata-dsv41" --pack "$pack" --gpus 0 --max-context 4096 --parallel 1 \
        --experts 6 --dspark none --vision off --expert-profile none --serve
else
    # Compile the pinned Pack, Geo and Engram dispatch verbatim, without device setup.
    cu=$src/src/dsv41/ds4_model.cu
    {
        cat <<'CPP'
#include <cerrno>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include "ds4_os.hpp"
using namespace strata::ds4;
CPP
        sed -n '342,591p' "$cu"
        cat <<'CPP'
int main(int, char** argv) {
    Pack pk;
    Geo g;
    std::string err;
    if (!pk.load(argv[1], err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    g.from(pk);
    if (pk.eg_layers < 1 || pk.eg_layers != int(g.eg_layers.size())) return 1;
    for (int li = 0; li < pk.eg_layers; ++li) {
CPP
        sed -n '3449,3472p' "$cu"
        echo '    }'
        echo '}'
    } > "$tmp/guard.cpp"
    "${CXX:-c++}" -std=c++17 -I"$src/src/dsv41" "$tmp/guard.cpp" -o "$tmp/guard"
    set -- "$tmp/guard" "$pack"
fi

rc=0
"$@" </dev/null > "$tmp/log" 2>&1 || rc=$?
cat "$tmp/log"
if [ "$rc" -ne 2 ] || grep -q '^READY' "$tmp/log" ||
    ! grep -Eq '^ds4: Engram layer [0-9]+: engram\.embed\.weight type Q5_K is not one the Engram reader handles \(MXFP8, Q6_K, IQ4_NL\)$' "$tmp/log"; then
    echo "INCONCLUSIVE mode=$mode rc=$rc: expected Strata's Q5_K refusal before READY" >&2
    exit 1
fi
echo "UNSUPPORTED mode=$mode rc=$rc reason=Q5_K_Engram"
