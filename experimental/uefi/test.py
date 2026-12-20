"""Boot only private, generated images. No input image or device parameters."""
from pathlib import Path
import shutil
from struct import pack
import subprocess
import tempfile
from zlib import crc32


def boot(root, expected, *, nvme=False):
    shutil.copyfile("/usr/share/OVMF/OVMF_VARS_4M.fd", root / "vars.fd")
    media = (["-drive", "if=none,id=cache,format=raw,file=scratch.img",
              "-device", "nvme,drive=cache,serial=ctx-test"]
             if nvme else ["-drive", "if=virtio,format=raw,file=scratch.img"])
    result = subprocess.run([
        "qemu-system-x86_64", "-machine", "q35,accel=tcg", "-m", "384",
        "-display", "none", "-serial", "file:serial.log", "-monitor", "none",
        "-nic", "none", "-no-reboot", "-device", "isa-debug-exit,iobase=0xf4,iosize=4",
        "-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd",
        "-drive", "if=pflash,format=raw,file=vars.fd",
        "-drive", "if=virtio,format=raw,file=boot.img,snapshot=on",
        *media,
    ], cwd=root, timeout=90)
    if result.returncode != 2 * expected + 1:
        print((root / "serial.log").read_bytes()[-1600:])
        raise RuntimeError(f"QEMU exit {result.returncode}, expected {2 * expected + 1}")


def slot(generation, data):
    header = pack("<4sQQ", b"P6v1", generation, len(data)).ljust(508, b"\0")
    return pack("<I", crc32(header + data)) + header + data


def run(root):
    esp = str(root / "boot.img")
    subprocess.run(["mformat", "-i", esp, "-C", "-T", "32768", "::"], check=True)
    subprocess.run(["mmd", "-i", esp, "::EFI", "::EFI/BOOT"], check=True)
    subprocess.run(["mcopy", "-i", esp, "build/BOOTX64.EFI", "::EFI/BOOT/"], check=True)
    disk = root / "scratch.img"
    with disk.open("xb") as sparse:
        sparse.truncate(512 << 20)
        sparse.write(b"context.asm/P6/scratch/v1/512MiB\0" + b"2d0fc4e8-537f-47bd-b715-5469ac43c614")
    boot(root, 0x15, nvme=True)
    print("PASS 128 MiB write on sparse 512 MiB emulated NVMe", flush=True)
    boot(root, 0x16, nvme=True)
    print("PASS cold read of 128 MiB, every byte checked", flush=True)

    image = bytearray(4 << 20)
    marker = b"context.asm/P6/scratch/v1\0" + b"9feb27ad-3932-4cd2-be1a-915a384b6ffa"
    image[:len(marker)] = marker
    image[-512:] = b"!" * 512
    disk.write_bytes(image)
    boot(root, 0x10)
    previous = slot(2, b"\0\xff\x81" + b"Z" * 1022)
    newest = slot(3, b"\xa5" * 511 + bytes(266))
    a, b = 512, 4096 * 512
    image[a:a + len(newest)] = newest
    image[b:b + len(previous)] = previous
    if disk.read_bytes() != image:
        raise AssertionError("unexpected disk bytes after writes")
    print("PASS native writes, bounds, CRC, full image comparison", flush=True)

    def restore(label, expected, *, inject=False):
        if inject:
            disk.write_bytes(image)
        boot(root, expected)
        if disk.read_bytes() != image:
            raise AssertionError(f"{label}: unexpected write")
        print("PASS", label, flush=True)

    restore("cold read of newest record", 0x11)
    image[a + 512] ^= 1
    restore("damaged body falls back", 0x12, inject=True)
    image[a + 512] ^= 1
    image[a:a + 512] = bytes(512)
    restore("missing commit falls back", 0x12, inject=True)
    image[a:a + 512] = newest[:512]
    image[a + 16:a + 24] = b"\xff" * 8
    restore("torn length falls back", 0x12, inject=True)
    image[b + 8] ^= 1
    restore("both slots corrupt", 0x14, inject=True)
    image[a:b + 512] = bytes(b)
    image[511] ^= 1
    restore("signature mismatch refused", 0x13, inject=True)


with tempfile.TemporaryDirectory(dir="build") as tmp:
    run(Path(tmp).resolve())
