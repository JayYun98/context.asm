"""Behavior of the Python owner wrapper, including the real socket ABI."""
from concurrent.futures import ThreadPoolExecutor
import errno
from pathlib import Path
import random
import socket
import struct
import tempfile
import unittest
from unittest.mock import patch

from context_asm import Append, Cache, Config, Record, Replace


DOMAIN = bytes(range(32))
CONFIG = Config(slots=4, page_bytes=4096, record_limit=32768, ram_bytes=32768,
                storage_bytes=65536)
KEY = [0xFFFFFFFF, 0, 37]
PAYLOAD = bytes(range(256)) * 32 + b"\0test"


class PythonClient(unittest.TestCase):
    def test_region_reopen_and_sharing(self):
        kv, tail = bytes(range(256)) * 16, b"\0state"
        child = KEY + [92]
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, CONFIG) as db:
                db.put(KEY, kv + tail + b"raw")
                start = db.metrics()["written_bytes"]
                db.capture_regions(KEY, child, iter([
                    Append(len(kv), b"\x00new"), Replace(len(tail), b"x\x00y"), Append(3)
                ]))
                self.assertEqual(db.metrics()["written_bytes"] - start, 10)
            with Cache(DOMAIN, folder, CONFIG) as db:
                self.assertEqual(db.match(child, exact=True).payload, kv + b"\0newx\0yraw")
                self.assertEqual(db.match(KEY, exact=True).payload, kv + tail + b"raw")

    def test_region_validation_and_lifetime(self):
        with Cache(DOMAIN, config=CONFIG) as db:
            db.put(KEY, b"parent")
            child = KEY + [91]
            for parts in ([], [Replace(6, b"")], [Append(6, bytearray(3))], [Append(0)]):
                with self.assertRaises(ValueError):
                    db.capture_regions(KEY, child, parts)
            with self.assertRaises(OSError) as e:
                db.capture_regions(KEY, child, [Append(5)])
            self.assertEqual(e.exception.errno, errno.EINVAL)
            self.assertIsNone(db.match(child, exact=True))
            with patch.object(db._lib, "cc_capture_regions", None):
                with self.assertRaises(NotImplementedError):
                    db.capture_regions(KEY, child, [Append(6)])

            def closing():
                yield Append(6)
                db.close()

            with self.assertRaisesRegex(RuntimeError, "closed"):
                db.capture_regions(KEY, child, closing())

    def test_prefix_costs_and_admission(self):
        prompt = tuple(range(9))
        config = Config(4, 32768, 4096, 4096, 65536)
        with tempfile.TemporaryDirectory() as folder, Cache(DOMAIN, folder, config) as db:
            db.put(prompt[:8], b"long")
            db.put(prompt[:4], b"short")
            db.set_costs(ram=1, file=60, token=10)
            before = db.metrics()
            plan = db.plan_prefix(prompt, alignment=4)
            self.assertEqual((plan.tokens, plan.restore, plan.total, plan.cold), (4, 1, 51, 90))
            self.assertFalse(plan.should_save(expected_hits=1, restore_cost=5, write_cost=45,
                                              retention_cost=1))
            self.assertTrue(plan.should_save(expected_hits=2, restore_cost=5, write_cost=45,
                                             retention_cost=1))
            self.assertEqual(db.plan_prefix(prompt, limit=3).tokens, 0)
            self.assertEqual(db.plan_prefix(prompt, alignment=3).tokens, 0)
            self.assertEqual(db.plan_prefix([0, 1, 2, 9, 4]).tokens, 0)
            self.assertEqual(before, db.metrics())
            self.assertEqual(db.match(prompt[:plan.tokens], exact=True).payload, b"short")
            db.set_costs(ram=1, file=25, token=10)
            self.assertEqual(db.plan_prefix(prompt).tokens, 8)
            self.assertEqual(db.plan_prefix(prompt, limit=7).tokens, 4)
            db.set_costs(ram=40, file=80, token=10)
            self.assertEqual(db.plan_prefix(prompt).tokens, 0)
            self.assertEqual(db.match(prompt).payload, b"long")
            with self.assertRaises(ValueError):
                db.plan_prefix(prompt, alignment=0)

    def test_prefix_cost_overflow_and_staged_import(self):
        ids = tuple(range(5))
        high = (1 << 64) - 1
        with tempfile.TemporaryDirectory() as folder, Cache(DOMAIN, folder, CONFIG) as db:
            with self.assertRaises(OSError) as e:
                db.plan_prefix(ids)
            self.assertEqual(e.exception.errno, errno.EINVAL)
            db.put(ids[:3], b"x" * 4096)
            db.put(ids[:4], b"y" * 4096 + b"z")
            db.set_costs(ram=high, file=high, token=high - 1)
            # Both totals saturate, but restoring three tokens still costs one unit less.
            plan = db.plan_prefix(ids)
            self.assertEqual((plan.tokens, plan.total), (3, high))
            with Cache(DOMAIN, config=CONFIG) as peer:
                peer.put(ids[:3], b"w" * 4096 + b"j")
                db.import_record(peer.export(ids[:3]))
            db.set_costs(ram=1, file=1, token=10)
            self.assertEqual(db.plan_prefix(ids).tokens, 4)
            plan = db.plan_prefix(ids, limit=3)
            self.assertEqual((plan.tokens, plan.restore), (3, 2))
            self.assertEqual(db.match(ids[:3], exact=True).payload, b"w" * 4096 + b"j")

    def test_lazy_sizes_follow_updates_without_the_optional_symbol(self):
        with tempfile.TemporaryDirectory() as folder, Cache(DOMAIN, folder, CONFIG) as db:
            with patch.object(db._lib, "cc_key_size", None, create=True):
                db.put(KEY, b"a")
                sizes = db.key_sizes([KEY, KEY])
                self.assertEqual(next(sizes), 1)
                db.put(KEY, b"ab")
                self.assertEqual(next(sizes), 2)
                self.assertEqual(db.metrics()["read_bytes"], 0)

    def test_group_publication_and_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            items = [([1], b"part\0a"), ([2, 3], PAYLOAD)]
            with Cache(DOMAIN, folder, CONFIG) as cache:
                cache.put_many(items)
                with self.assertRaises(ValueError):
                    cache.put_many([([1], b"changed"), ([4], b"")])
                with self.assertRaises(OSError) as duplicate:
                    cache.put_many([([1], b"changed"), ([1], b"other")])
                self.assertEqual(duplicate.exception.errno, errno.EINVAL)
                self.assertEqual(cache.match([1]).payload, items[0][1])
            with Cache.inspect(folder) as reader:
                self.assertEqual(reader.generation, 1)
                self.assertEqual(list(reader.key_sizes([[1], [1, 2], [2], [2, 3]])),
                                 [6, 0, 0, len(PAYLOAD)])
                self.assertEqual(reader.metrics()["read_bytes"], 0)
                self.assertEqual({k: reader.match(k).payload for k, _ in reader.entries()},
                                 {tuple(k): data for k, data in items})
                with self.assertRaises(OSError) as failure:
                    reader.put_many(items)
                self.assertEqual(failure.exception.errno, errno.EROFS)

    def test_group_limits_apply_before_deduplication(self):
        unit = 1 << 20
        config = Config(128, 2 * unit, unit, 0, 4 * unit)
        full = bytes(unit - 84)  # 80-byte record header and one 4-byte ID
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, config) as writer:
                writer.put_many([([i], full) for i in range(128)])
                self.assertEqual(writer.metrics()["written_bytes"], len(full))
                for common, last in [(full, full + b"!"), (b"a", bytes(unit + 1))]:
                    items = [([i], common) for i in range(127)] + [([127], last)]
                    with self.assertRaises(OSError) as error:
                        writer.put_many(items)
                    self.assertEqual(error.exception.errno, errno.ENOSPC)
            with Cache.inspect(folder) as reader:
                self.assertEqual(reader.generation, 1)
                self.assertEqual(reader.match([127], exact=True).payload, full)

    def test_group_shared_and_corrupt_interior_page(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Config(4, 32768, 4096, 0, 65536)
            a, b, c, d = (bytes([i]) * 4096 for i in range(4))
            items = [([1], a + b + c + d + b"tail"),
                     ([2], a + b + a + b"other")]
            with Cache(DOMAIN, folder, config) as writer:
                writer.put_many(items)
                self.assertEqual(writer.metrics()["shared_pages"], 3)
            with Cache.inspect(folder) as reader:
                for key, data in items:
                    self.assertEqual(reader.match(key, exact=True).payload, data)
            with Path(folder, "ctx.pages").open("r+b") as pages:
                pages.seek(2 * config.page_bytes + 30)
                pages.write(b"!")
            with Cache.inspect(folder) as reader:
                self.assertIsNone(reader.match([1], exact=True))
                self.assertEqual(reader.match([2], exact=True).payload, items[1][1])
                self.assertEqual(reader.metrics()["rejected"], 1)

    def test_group_rechecks_owner_after_iterating_keys(self):
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, CONFIG) as writer:
                def closed_key():
                    writer.close()
                    yield 1

                with self.assertRaisesRegex(RuntimeError, "cache is closed"):
                    writer.put_many([(closed_key(), b"data")])
            self.assertFalse(Path(folder, "ctx.index").exists())

    def test_group_distinguishes_last_token_after_64_equal_bytes(self):
        prefix = tuple(range(16))
        first, second = prefix + (0,), prefix + (1 << 24,)
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, CONFIG) as writer:
                writer.put_many([(first, b"a"), (second, b"bb")])
            with Cache.inspect(folder) as view:
                self.assertEqual(list(view.key_sizes([first, second, prefix])), [1, 2, 0])
                self.assertEqual(view.match(first).payload, b"a")
                self.assertEqual(view.match(second).payload, b"bb")

    def test_fork_export_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, CONFIG) as cache:
                cache.put(KEY, PAYLOAD)
                self.assertIsNone(cache.match(KEY + [2], exact=True))
                self.assertEqual(cache.match(KEY, exact=True).payload, PAYLOAD)
                hit = cache.match(KEY + [2])
                self.assertEqual(hit.tokens, 3)
                self.assertEqual(hit.tier, "ram")
                cache.fork(KEY, KEY + [2], len(PAYLOAD), [(4095, b"\0m")])
                # The original's 4 KiB pages are identical, and the child
                # still references its unchanged five-byte tail.
                self.assertEqual(cache.metrics()["shared_pages"], 2)
                self.assertEqual(Record.decode(cache.export(KEY)).payload, PAYLOAD)
                with self.assertRaises(BlockingIOError):
                    Cache.inspect(folder)
                with ThreadPoolExecutor(max_workers=1) as pool:
                    with self.assertRaises(RuntimeError):
                        pool.submit(cache.match, KEY).result()
            self.assertEqual(hit.payload, PAYLOAD)
            cache.close()
            with self.assertRaises(RuntimeError):
                cache.metrics()
            with Cache.inspect(folder) as offline:
                self.assertEqual(offline.generation, 2)
                self.assertEqual(len(offline.entries()), 2)
                expected = PAYLOAD[:4095] + b"\0m" + PAYLOAD[4097:]
                self.assertEqual(offline.match(KEY + [2]).payload, expected)
                with self.assertRaises(OSError) as ctx:
                    offline.put(KEY, b"wrong")
                self.assertEqual(ctx.exception.errno, errno.EROFS)
            with Cache(DOMAIN, folder, CONFIG) as cache:
                self.assertFalse(cache.submit(KEY + [8], exact=True))
                self.assertTrue(cache.submit(KEY, exact=True))
                status = cache.complete(False)
                self.assertEqual(cache.complete() if status is None else status, len(KEY))
                self.assertEqual(cache.match(KEY).tier, "ram")

    def test_errors(self):
        for conf in (Config(io="noop"), Config(page_bytes=5012), Config(slots=-1),
                     Config(ram_bytes=1 << 64), Config(storage_bytes=123)):
            with self.assertRaises(ValueError):
                Cache(DOMAIN, config=conf)
        with Cache(DOMAIN, config=CONFIG) as cache:
            for ids in ([-1], [1 << 32], [], [True], [1.5]):
                with self.assertRaises(ValueError):
                    cache.put(ids, PAYLOAD)
            cache.put(KEY, PAYLOAD)
            with self.assertRaises(OSError):
                cache.fork(KEY, [2], 10, [(1, b"abc"), (2, b"x")])
            raw = cache.export(KEY)
            self.assertIsNone(cache.match([2]))
            for bad in (raw[:-1], raw + b"x", raw[:-1] + b"!", bytes(84)):
                with self.assertRaises(ValueError):
                    cache.import_record(bad)
            with Cache(bytes(32), config=CONFIG) as other:
                with self.assertRaises(ValueError):
                    other.import_record(raw)
            self.assertEqual(cache.match(KEY).payload, PAYLOAD)

    def test_fork_never_uses_shadowed_base(self):
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, config=CONFIG) as source, Cache(DOMAIN, folder, CONFIG) as dest:
                dest.put(KEY, b"older")
                source.put(KEY, b"new")
                dest.import_record(source.export(KEY))
                self.assertEqual(dest.match(KEY, exact=True).payload, b"new")
                self.assertEqual(list(dest.key_sizes([KEY])), [5])
                with self.assertRaises(OSError) as failure:
                    dest.fork(KEY, [9], 4, [(3, b"!")])
                self.assertEqual(failure.exception.errno, errno.EAGAIN)
                self.assertIsNone(dest.match([9]))
                dest.flush(KEY)
                dest.fork(KEY, [9], 4, [(3, b"!")])
            with Cache.inspect(folder) as view:
                self.assertEqual(view.match([9]).payload, b"new!")

    def test_branch_pressure(self):
        rng = random.Random(1103)
        page = CONFIG.page_bytes
        live = {(0,): bytes(5 * page)}
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, CONFIG) as cache:
                cache.put([0], live[(0,)])
            for _ in range(8):
                with Cache(DOMAIN, folder, CONFIG) as cache:
                    for step in range(16):
                        base = rng.choice(list(live))
                        dest = base if step % 5 == 0 else (rng.randrange(8),)
                        n = rng.randint(1, 6 * page)
                        expected = bytearray(live[base][:n].ljust(n, b"\0"))
                        cuts = sorted(rng.sample(range(n + 1), 2 if n < 5 else 6))
                        edits = []
                        for a, b in zip(cuts[::2], cuts[1::2]):
                            patch = bytes([rng.randrange(4)]) * (b - a)
                            expected[a:b] = patch
                            edits.append((a, patch))
                        cache.fork(base, dest, n, edits)
                        live[dest] = bytes(expected)
                        entries = dict(cache.entries())
                        self.assertIn(dest, entries)
                        live = {k: live[k] for k in entries}
                        pages = [p[i:i+page] for p in live.values() for i in range(0, len(p), page)]
                        stats = cache.metrics()
                        self.assertEqual(stats["references"], len(pages))
                        self.assertEqual(stats["unique_pages"], len(set(pages)))
                        self.assertLessEqual(stats["storage_bytes"], CONFIG.storage_bytes)
                        for k, data in live.items():
                            self.assertEqual(cache.match(k, exact=True).payload, data)
            with Cache.inspect(folder) as reader:
                self.assertEqual(live, {k: reader.match(k).payload for k, _ in reader.entries()})

    def test_peer_staging(self):
        def send(peer):
            with Cache(DOMAIN, config=CONFIG) as source:
                source.put(KEY, PAYLOAD)
                return source.serve(peer)

        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(max_workers=1) as pool:
            for persist in (False, True):
                with Cache(DOMAIN, folder, CONFIG) as dest:
                    a, b = socket.socketpair()
                    with a, b:
                        for sock in (a, b):
                            for opt in (socket.SO_RCVTIMEO, socket.SO_SNDTIMEO):
                                sock.setsockopt(socket.SOL_SOCKET, opt, struct.pack("ll", 5, 0))
                        serving = pool.submit(send, a)
                        self.assertEqual(dest.fetch(b, KEY + [1]), len(KEY))
                        self.assertTrue(serving.result())
                    self.assertEqual(dest.match(KEY).payload, PAYLOAD)
                    self.assertFalse((Path(folder) / "ctx.index").exists())
                    if persist:
                        dest.flush(KEY)
                with Cache(DOMAIN, folder, CONFIG) as reopened:
                    self.assertEqual(reopened.match(KEY) is not None, persist)


if __name__ == "__main__":
    unittest.main()
