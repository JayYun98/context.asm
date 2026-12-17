#!/usr/bin/env bash
# Test the pinned expert store with both ordinary buffered files and O_DIRECT.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?pass the build directory used by ds41/build.sh}
src="$out/upstream-e625ac9a3438a1bc647d616028f574f738eb926e"
make -C "$here/.." build/ds41-read.o
python3 "$here/overlay.py" "$src"
for test in "$here/test_ring.cpp" "$src/tests/ds4_store_test.cpp"; do
    exe="$out/$(basename "$test" .cpp)"
    g++ -O2 -std=c++20 -pthread -I"$src/src/ds4" -I"$here" "$test" \
        "$here/pager.cpp" "$here/../build/ds41-read.o" -luring -o "$exe"
    rc=0
    timeout 90 "$exe" || rc=$?
    if [[ $rc == 77 && $test == "$here/test_ring.cpp" ]]; then
        echo 'SKIP io_uring: only the native fallback can run here' >&2
    elif [[ $rc != 0 ]]; then
        exit "$rc"
    fi
done
