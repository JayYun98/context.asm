"""Independent v1 checksum, also used to inject valid envelopes with invalid engine bytes."""
import struct


# Exported by unmodified d82ed06, before ABI v1. Both unaligned payload and tail.
DOMAIN = bytes(range(32))
KEY = [1, 0xaabbccdd, 0xffffffff]
STATE = b"\x00KV\xffstate\x00"
LEGACY = bytes.fromhex(
    "43545841534d3031660000000000000003000000000000000a00000000000000"
    "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
    "702d53cd2a8b5818000000000000000001000000ddccbbaaffffffff004b56ff"
    "737461746500"
)


def seal(record):
    body = record[:64] + record[72:]
    end = len(body) - len(body) % 8
    digest = 0xcbf29ce484222325
    for word, in struct.iter_unpack("<Q", body[:end]):
        digest = ((digest ^ word) * 0x100000001b3) % (1 << 64)
    for byte in body[end:]:
        digest = ((digest ^ byte) * 0x100000001b3) % (1 << 64)
    return record[:64] + struct.pack("<Q", digest) + record[72:]
