# UEFI checkpoint storage

Run from the repository root in the Linux amd64 `llmasm-core-checks:qemu` image:

```sh
make -C experimental/uefi
make -C experimental/uefi test
```

NASM and GNU ld with `i386pep` support build `build/cache.obj` and the QEMU test application `build/BOOTX64.EFI`. Both use native x86-64 code without libc. The test needs Python 3, mtools, QEMU with TCG, and the 4M OVMF files in `/usr/share/OVMF`.

Run the test application only through this disposable VM fixture. The runner creates a private FAT boot image, copies fresh firmware variables per boot, and generates the scratch images under `experimental/uefi/build/`. It takes no disk path. The 512 MiB image is sparse. The large test uses QEMU NVMe and writes a 128 MiB synthetic snapshot and compares every byte after a cold boot. The small test checks rotation, length limits, the entire disk against a Python CRC oracle, recovery from missing or damaged commits, and refusal of an altered marker.

## Storage ABI

Link `cache.obj` into an x64 EFI application. Call before `ExitBootServices` with EFIAPI register and stack conventions. Serialize calls and give one writer exclusive use of the medium. The module has static staging space for two headers and a 64 KiB transfer buffer.

| Entry | RCX | RDX | R8 | Successful RAX |
| --- | --- | --- | --- | --- |
| `cache_probe` | Block IO protocol pointer | unused | unused | 0 |
| `cache_write` | same | source | byte count | bytes committed |
| `cache_read` | same | destination | byte capacity | bytes restored |

Pass a valid contiguous buffer. Lengths are unsigned 64-bit values. Check signed RAX before consuming the result. Discard the destination on error because a failed transfer can leave partial data. The core owns the entire record, including namespace, tokens, and payload. Validate it in the core after reading. The module returns one latest intact snapshot and does no key lookup.

Errors in [cache.inc](cache.inc) are `-1` for unsuitable media, `-2` for I/O failure or inconsistent reread, `-3` for buffer or length errors, `-4` for empty media, and `-5` for corrupt or ambiguous state or generation overflow. A failed flush leaves commit status uncertain. Read again before retrying.

## Media format

Every call verifies the complete 512-byte marker at LBA 0 against the exact profile in [cache.asm](cache.asm). Only the test provisions this marker. The device must be present, writable, a whole medium with 512-byte blocks, and require at most 512-byte alignment. The test application requires one matching device.

| Image | Header LBAs | Maximum record |
| --- | --- | ---: |
| 4 MiB | 1 and 4096 | 2,096,128 bytes |
| 512 MiB | 1 and 524288 | 268,434,432 bytes |

The last block is reserved. Each header contains little-endian CRC32, ASCII `P6v1`, uint64 generation, uint64 byte length, and zero padding. The body starts in the following block. IEEE CRC32 covers header bytes 4 through 511 and the exact body without block padding. The marker indicates opt-in and the CRC detects accidental damage. Neither authenticates a writer.

A write invalidates the older or bad slot, writes the body, then commits the header. Each stage ends with `FlushBlocks`. The other slot remains available. If both headers are invalid, a new write can start at generation 1. A firmware read error aborts the operation. Recovery assumes the device honors flushes. The tests simulate torn media contents, not physical power loss.
