"""Independent v1 checksum, also used to inject valid envelopes with invalid engine bytes."""
import struct


def seal(record):
    body = record[:64] + record[72:]
    end = len(body) - len(body) % 8
    digest = 0xcbf29ce484222325
    for word, in struct.iter_unpack("<Q", body[:end]):
        digest = ((digest ^ word) * 0x100000001b3) % (1 << 64)
    for byte in body[end:]:
        digest = ((digest ^ byte) * 0x100000001b3) % (1 << 64)
    return record[:64] + struct.pack("<Q", digest) + record[72:]
