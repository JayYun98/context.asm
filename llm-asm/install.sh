#!/bin/sh
# Run on the host. Never patch a checkout.
set -eu
cd "$(dirname "$0")"
pin=db1c05124aa4dfb250560f8518cd8adb46e703fe
src=${1:-../../llm.asm}
engine=00-engine/kernels/sm86/qwen35-moe
mkdir -p build
if [ ! -f build/scheduler/scheduler.asm ]; then
    git -C "$src" archive "$pin:00-engine/runtime/scheduler" > build/scheduler.tar
    mkdir -p build/scheduler
    tar -xf build/scheduler.tar -C build/scheduler
    rm build/scheduler.tar
fi
if [ -f build/upstream/overlay.patch ] && cmp -s overlay.patch build/upstream/overlay.patch; then
    echo 'Using existing disposable llm-asm/build/upstream'
    exit 0
fi
mkdir build/upstream
git -C "$src" archive "$pin" "$engine" 00-engine/kernels/sm86/dense \
    00-engine/runtime/http-server shared > build/upstream/pin.tar
tar -xf build/upstream/pin.tar -C build/upstream
rm build/upstream/pin.tar
patch -s -F 0 -d "build/upstream/$engine" -p1 < overlay.patch
cp overlay.patch build/upstream/
cp context_q4.inc "build/upstream/$engine/"
echo "Prepared llm.asm $pin in llm-asm/build/upstream"
