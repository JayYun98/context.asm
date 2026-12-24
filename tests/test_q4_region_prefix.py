"""Exercise indexed host saves across processes through the pinned prefix ABI."""
import errno
import struct
import tempfile
import unittest

from context_asm import Cache
from gpu_parity import run
from test_q4_regions import RegionFixture


class Q4PrefixRegions(RegionFixture):
    full = "llm-asm/build/prefix-paged-fixture-2-qsa/mock"
    probe = "llm-asm/build/regions-prefix-fixture-qsa/probe"
    prompt = b"abcdefgh" * 256 + b"WXYZ?"
    stride = 2 * 8 + 256 + 64

    def test_extend_and_restart(self):
        with tempfile.TemporaryDirectory(dir="build") as store, \
                tempfile.TemporaryDirectory(dir="build") as reference:
            self.extend(store, self.prompt[:2049], "Indexed", 0)
            pieces = self.extend(store, self.prompt, "Indexed", 2048, (0, 8, 4, 4 * self.stride))
            self.assertEqual(run([self.full, "Indexed"], [self.prompt], 8, reference),
                             [(2053, 0, pieces)])
            with Cache.inspect(store) as db, Cache.inspect(reference) as full:
                self.assertEqual(db.domain, bytes([0x27]) * 32)
                key = self.prompt[:2052]
                payload = db.match(key, exact=True).payload
                self.assertEqual(payload, full.match(key, exact=True).payload)
                self.assertEqual(len(payload), 24 + 24 + 64 + 8192 * 9 * 4 + 2052 * self.stride)
                pos, prev, last, profile = struct.unpack_from("<QIIQ", payload)
                self.assertEqual((pos, prev, last), (2052, ord("Y"), ord("Z")))
                self.assertEqual(profile & (1 << 63 | 1 << 59), 1 << 63 | 1 << 59)
            self.extend(store, self.prompt, "Indexed", 2052)
            self.assertEqual(run([self.full, "Indexed"], [self.prompt], 8, store),
                             [(2053, 2052, pieces)])

    def test_rejected_extension_preserves_parent(self):
        prompt = b"!" + self.prompt[1:]
        with tempfile.TemporaryDirectory(dir="build") as store:
            self.extend(store, prompt[:2049], "Indexed", 0)
            with Cache.inspect(store) as db:
                parent = db.match(prompt[:2048], exact=True).payload
                generation = db.generation
            self.extend(store, prompt, "Indexed", 2048, (-errno.EINVAL, 8, 4, 4 * self.stride))
            with Cache.inspect(store) as db:
                self.assertEqual(db.generation, generation)
                self.assertEqual(db.match(prompt[:2048], exact=True).payload, parent)
                self.assertIsNone(db.match(prompt[:2052], exact=True))
            self.extend(store, prompt[:2049], "Indexed", 2048)


if __name__ == "__main__":
    unittest.main()
