#!/bin/sh
# Usage: PC_IO_IMAGE=name PC_IO_KERNEL=/path/to/bzImage tests/run-paged-io-vm.sh [static-elf]
set -eu
[ "$#" -le 1 ] || exit 2
root=$(CDPATH='' cd "$(dirname "$0")/.." && pwd)
work="$root/build/io-vm"
kernel=${PC_IO_KERNEL:-"$work/vmlinuz-virt"}
[ -r "$kernel" ] || { echo "Set PC_IO_KERNEL to a Linux x86-64 bzImage" >&2; exit 2; }
: "${PC_IO_IMAGE:?set PC_IO_IMAGE to a local amd64 image with GCC, Python 3 and QEMU}"
mkdir -p "$work"
run=$(mktemp -d "$work/vm.XXXXXXXX")
cleanup() {
    for f in "$run"/paged/* "$run"/*; do
        [ ! -f "$f" ] || rm "$f"
    done
    if [ -d "$run/paged" ]; then rmdir "$run/paged"; fi
    rmdir "$run"
}
trap cleanup EXIT
cp "$kernel" "$run/kernel"
if [ "$#" -eq 1 ]; then
    cp "$1" "$run/test"
else
    mkdir "$run/paged"
    cp "$root/paged/io.c" "$root/paged/io.h" "$root/paged/platform.h" "$run/paged/"
    cp "$root/tests/test_paged_io.c" "$run/"
fi

docker run --rm -i --pull=never --platform linux/amd64 --network none \
    --name "ctx-io-${run##*/}" -v "$run:/work" -w /work -e TMPDIR=/work \
    "$PC_IO_IMAGE" sh -eu <<'CONTAINER'
if [ ! -f test ]; then
    gcc -std=c11 -Wall -Wextra -Werror -O2 -ffreestanding -fno-stack-protector \
        -fPIC -fno-builtin -fvisibility=hidden -c paged/io.c
    ld -nostdlib -shared -z defs -o io.so io.o
    nm -u io.o > undefined
    [ ! -s undefined ] || { cat undefined; exit 1; }
    gcc -std=c11 -Wall -Wextra -Werror -O2 -static -I. test_paged_io.c io.o -o test
fi
readelf -h test | grep -q 'Machine:.*X86-64' || { echo "Expected x86-64 ELF" >&2; exit 2; }
if readelf -l test | grep -q INTERP; then
    echo "Expected a static ELF" >&2
    exit 2
fi

gcc -static -Os -s -o init -x c - <<'INIT'
#include <stdio.h>
#include <sys/mount.h>
#include <sys/reboot.h>
#include <sys/wait.h>
#include <unistd.h>
int main(void) {
    mount("proc", "/proc", "proc", 0, NULL);
    mount("devtmpfs", "/dev", "devtmpfs", 0, NULL);
    pid_t child = fork();
    if (!child) {
        execl("/test", "/test", NULL);
        perror("exec");
        _exit(127);
    }
    int status;
    if (child > 0 && waitpid(child, &status, 0) == child)
        printf("\nio_uring guest wait status %d\n", status);
    fflush(stdout);
    reboot(RB_POWER_OFF);
    return 1;
}
INIT

python3 - <<'PY'
from pathlib import Path
with open("guest.cpio", "wb") as f:
    def entry(name, mode, data=b"", major=0, minor=0):
        fields = (f.tell(), mode, 0, 0, 1, 0, len(data), 0, 0, major, minor, len(name)+1, 0)
        f.write(b"070701" + b"".join(b"%08x" % x for x in fields))
        f.write(name.encode() + b"\0")
        f.write(bytes(-f.tell() % 4))
        f.write(data)
        f.write(bytes(-f.tell() % 4))
    for d in ("dev", "proc", "tmp"):
        entry(d, 0o40755)
    entry("dev/console", 0o20600, major=5, minor=1)
    for name in ("init", "test"):
        entry(name, 0o100755, Path(name).read_bytes())
    entry("TRAILER!!!", 0)
PY

timeout 120 qemu-system-x86_64 -accel tcg -cpu max -m 512 -nic none \
    -display none -serial stdio -no-reboot -kernel kernel -initrd guest.cpio \
    -append 'console=ttyS0 quiet panic=1' > serial.log || { cat serial.log; exit 1; }
cat serial.log
tr -d '\r' < serial.log | grep -qx 'io_uring guest wait status 0'
CONTAINER
