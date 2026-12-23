#!/bin/sh
# Run on the host. Never patch a checkout.
set -eu
cd "$(dirname "$0")"
src=${1:-../../llm.asm}
engine=00-engine/kernels/sm86/qwen35-moe
mkdir -p build
case ${Q4_PROFILE:-legacy} in
    legacy)
        pin=db1c05124aa4dfb250560f8518cd8adb46e703fe
        dest=build/upstream
        patches="overlay.patch async.patch parity.patch"
        ;;
    prefix)
        pin=27dd4b655f5f3fd95bd1eb1e91c1fb80377e65b3
        dest=build/upstream-prefix
        patches=prefix.patch
        ;;
    *) echo "Unknown Q4_PROFILE" >&2; exit 1 ;;
esac
if [ "$dest" = build/upstream ] && [ ! -f build/scheduler/scheduler.asm ]; then
    git -C "$src" archive "$pin:00-engine/runtime/scheduler" > build/scheduler.tar
    mkdir -p build/scheduler
    tar -xf build/scheduler.tar -C build/scheduler
    rm build/scheduler.tar
fi
if [ -d "$dest" ]; then
    for patchfile in $patches; do
        if ! cmp -s "$patchfile" "$dest/$patchfile"; then
            echo "Stale $patchfile: move llm-asm/$dest aside and reinstall." >&2
            exit 1
        fi
    done
    echo "Using existing disposable llm-asm/$dest"
    exit 0
fi
tmp=$(mktemp -d build/install.XXXXXX)
git -C "$src" archive "$pin" "$engine" 00-engine/kernels/sm86/dense \
    00-engine/runtime/http-server shared > "$tmp/pin.tar"
tar -xf "$tmp/pin.tar" -C "$tmp"
rm "$tmp/pin.tar"
for patchfile in $patches; do
    case $patchfile in
        parity.patch) target=$tmp ;;
        *) target=$tmp/$engine ;;
    esac
    patch -s -F 0 -d "$target" -p1 < "$patchfile"
    cp "$patchfile" "$tmp/"
done
if [ "$dest" = build/upstream ]; then
    cp context_q4.inc "$tmp/$engine/"
fi
mv "$tmp" "$dest"
echo "Prepared llm.asm $pin in llm-asm/$dest"
