import ctypes as C
import os
import socket
import threading
import tempfile
from pathlib import Path
import random
import struct
import unittest
from collections import OrderedDict
from peer import deadline, transfer

lib = C.CDLL("./build/libcontext.so")
P, N = C.c_void_p, C.c_uint64


class Result(C.Structure):
    _fields_ = [("tokens", N), ("length", N)]


def bind(name, result, *args):
    fn = getattr(lib, "cc_" + name)
    fn.argtypes, fn.restype = args, result
    return fn


create = bind("create", P, N, N, P)
destroy = bind("destroy", N, P)
put = bind("put", N, P, P, N, P, N)
match = bind("match", Result, P, P, N, P, N)
export = bind("export", Result, P, P, N, P, N)
ingest = bind("import", N, P, P, N)
tier = bind("tier", N, P)
status = bind("status", C.c_long, P)


def ids(key):
    return struct.pack("<%dI" % len(key), *key)


def save(c, k, value):
    return put(c, ids(k), len(k), value, len(value))


def read(c, k, cap=4096, fn=match):
    buf = C.create_string_buffer(cap)
    result = fn(c, ids(k), len(k), buf, cap)
    return result.tokens, buf.raw[:result.length]


attach = bind("bind", N, P, N, N)
prefetch = bind("prefetch", N, P, P, N)
schedule = bind("schedule", N, P, P, N, N)


fetch = bind("fetch", C.c_long, P, N, P, N)
serve = bind("serve", C.c_long, P, N)


class Cache(unittest.TestCase):
    def test_tcp(self):
        c, fd, root = self.disk(slots=1, limit=2**21)
        value = bytes(range(251)) * 5000
        save(c, (7, 8), value)
        save(c, (3,), b"resident")
        client = self.pool(limit=2**21)
        other = self.pool(domain=b"z"*32)
        for target, key, expected in ((client, (7, 8, 9), 2),
                                      (client, (11,), 0), (other, (3,), 0)):
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                with socket.create_connection(listener.getsockname()) as conn:
                    peer, _ = listener.accept()
                    with peer:
                        deadline(peer)
                        deadline(conn)
                        result = []
                        t = threading.Thread(target=lambda: result.append(serve(c, peer.fileno())))
                        t.start()
                        n = fetch(target, conn.fileno(), ids(key), len(key))
                        t.join(5)
                        self.assertEqual(result, [int(expected > 0)])
                        self.assertEqual(n, expected)
        self.assertEqual(read(client, (7, 8, 9), 2**21), (2, value))
        self.assertEqual(read(other, (3,)), (0, b""))

    def test_static_bridge(self):
        src, _, source = self.disk()
        dest, _, destination = self.disk()
        save(src, (3, 5), b"state")
        transfer(source, destination, b"a"*32, ids((3, 5, 7)))
        self.assertEqual(read(dest, (3, 5, 7)), (2, b"state"))
        self.assertEqual(tier(dest), 2)

    def test_bad_peer(self):
        c, other = self.pool(slots=1), self.pool()
        save(c, (7,), b"resident")
        save(other, (2,), b"other")
        packet = read(other, (2,), fn=export)[1]
        for reply, k in [(packet, (9,)), (packet[:-1], (2,)),
                         (packet[:-1]+b"x", (2,)), (b"?", (2,)),
                         (packet[:8]+b"\\xff"*72, (2,))]:
            s, p = socket.socketpair()
            with s, p:
                p.sendall(reply)
                p.shutdown(socket.SHUT_WR)
                self.assertEqual(fetch(c, s.fileno(), ids(k), 1), -1)
                self.assertEqual(read(c, (7,)), (1, b"resident"))
        s, p = socket.socketpair()
        with s, p:
            p.close()
            self.assertEqual(fetch(c, s.fileno(), ids((2,)), 1), -1)
        s, p = socket.socketpair()
        with s, p:
            p.sendall(b"CTXGET01"+b"\\xff"*40)
            self.assertEqual(serve(c, s.fileno()), -1)

    def disk(self, **kwargs):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        fd = os.open(root, os.O_DIRECTORY)
        self.addCleanup(os.close, fd)
        c = self.pool(**kwargs)
        self.assertTrue(attach(c, fd, 8))
        return c, fd, root

    def test_restart_and_schedule(self):
        c, fd, root = self.disk(slots=1, limit=2**21)
        a, b = (1, 2, 3), (2,)
        payload = bytes(range(256)) * 4096
        self.assertTrue(save(c, a, payload))
        self.assertEqual(status(c), 0)
        self.assertTrue(save(c, b, b"B"))
        self.assertEqual(status(c), 0)
        self.assertEqual(len(list(root.iterdir())), 2)
        new = self.pool(slots=1, limit=2**21)
        self.assertTrue(attach(new, fd, 8))
        buf = C.create_string_buffer(ids(a))
        queue = (N * 4)(C.addressof(buf), 1, C.addressof(buf), 3)
        self.assertEqual(schedule(new, queue, 2, 0), 0)
        self.assertEqual(schedule(new, queue, 2, 1), 1)
        self.assertEqual(read(new, a+(9,), 2**21), (3, payload))
        self.assertEqual(tier(new), 2)
        self.assertEqual(prefetch(new, ids(a), 3), 0)
        self.assertEqual(read(new, a, 2**21), (3, payload))
        self.assertEqual(tier(new), 1)
        self.assertEqual(read(new, b), (1, b"B"))
        self.assertEqual(read(new, a, 2**21), (3, payload))
        wrong = self.pool(domain=b"x"*32)
        attach(wrong, fd, 8)
        self.assertEqual(read(wrong, b), (0, b""))

    def test_disk_fallback(self):
        c, fd, root = self.disk()
        key = (5, 4)
        save(c, key, b"target")
        disk, = root.iterdir()
        original = disk.read_bytes()
        new = self.pool(slots=1)
        save(new, (5,), b"short")
        attach(new, fd, 8)
        for bad in (original[:-1], original + b"x", original[:-1]+b"Z",
                    original[:8] + b"\xff"*8 + original[16:]):
            disk.write_bytes(bad)
            self.assertEqual(read(new, key), (1, b"short"))
            self.assertEqual(tier(new), 1)
        disk.write_bytes(original)
        self.assertEqual(read(new, key), (2, b"target"))
        self.assertEqual(tier(new), 2)
        attach(c, 999999, 8)
        self.assertTrue(save(c, key, b"changed"))
        self.assertLess(status(c), 0)
        self.assertEqual(read(c, key), (2, b"changed"))
        self.assertEqual(disk.read_bytes(), original)

    def test_probing_long_keys(self):
        c, fd, root = self.disk(slots=1)
        a = (1,)*240
        b = a[:-1]+(9,)
        for key, value in ((a, b"A"), (b, b"B"), (b, b"B2")):
            self.assertTrue(save(c, key, value))
            self.assertEqual(status(c), 0)
        self.assertEqual(len(list(root.iterdir())), 2)
        new = self.pool()
        attach(new, fd, 8)
        self.assertEqual(read(new, a), (len(a), b"A"))
        self.assertEqual(read(new, b), (len(b), b"B2"))

    def test_replace_and_collision(self):
        c, fd, root = self.disk()
        attach(c, fd, 1)
        for value in (b"first", b"replacement"):
            self.assertTrue(save(c, (9,), value))
            self.assertEqual(status(c), 0)
        fresh = self.pool()
        attach(fresh, fd, 1)
        self.assertEqual(read(fresh, (9,)), (1, b"replacement"))
        save(c, (4,), b"collision")
        self.assertEqual(len(list(root.iterdir())), 1)
        cold = self.pool()
        attach(cold, fd, 1)
        self.assertEqual(read(cold, (9,)), (0, b""))
        self.assertEqual(read(cold, (4,)), (1, b"collision"))

    def pool(self, slots=2, limit=4096, domain=b"a"*32):
        c = create(slots, limit, domain)
        self.assertTrue(c)
        self.addCleanup(destroy, c)
        return c

    def test_lru_and_atomic_failures(self):
        c = self.pool(limit=99)
        a, b, d = (7, 5), (7, 4), (8,)
        self.assertEqual(save(c, a, b"A"*11), 1)
        self.assertEqual(save(c, b, b"B"), 1)
        self.assertEqual(read(c, a+(6,)), (2, b"A"*11))
        self.assertEqual(save(c, d, b"D"), 1)
        self.assertEqual(read(c, b), (0, b""))
        self.assertEqual(save(c, a, b"x"*12), 0)
        self.assertEqual(read(c, a, 10), (0, b""))
        self.assertEqual(read(c, a), (2, b"A"*11))
        self.assertEqual(read(c, (7,)), (0, b""))
        self.assertFalse(create(0, 4096, b"x"*32))
        self.assertFalse(put(c, None, 2**64-1, None, 1))

    def test_large_put_wire_compatibility(self):
        c, other = self.pool(limit=16384), self.pool(limit=16384)
        for key in ((4,), (4, 5), tuple(range(32))):
            for size in [4095, *range(4096, 4128), 8192]:
                body = bytes((i + size) % 251 for i in range(size))
                self.assertEqual(save(c, key, body), 1)
                n, record = read(c, key, 16384, fn=export)
                self.assertEqual(n, len(key))
                self.assertTrue(ingest(other, record, len(record)))
                self.assertEqual(read(other, key, 16384), (len(key), body))

    def test_put_from_replaced_slot(self):
        borrow = bind("borrow_exact", Result, P, P, N, P)
        c = self.pool(slots=1, limit=16384)
        payload = bytes(range(251)) * 20
        self.assertTrue(save(c, (1,), payload))
        view = P()
        self.assertEqual(borrow(c, ids((1,)), 1, C.byref(view)).length, len(payload))
        # The longer key would overwrite the first four source bytes.
        self.assertTrue(put(c, ids((2, 3)), 2, view, len(payload)))
        self.assertEqual(read(c, (2, 3), 16384), (2, payload))
        self.assertEqual(borrow(c, ids((2, 3)), 2, C.byref(view)).length, len(payload))
        self.assertTrue(put(c, view, 4, b"new", 3))
        self.assertEqual(read(c, struct.unpack("<4I", payload[:16])), (4, b"new"))

    def test_put_extends_without_clobbering_prefix(self):
        c = self.pool()
        self.assertEqual(save(c, (4,), b"short"), 1)
        self.assertEqual(save(c, (4, 1), b"long"), 1)
        self.assertEqual(save(c, (4, 1), b"updated"), 1)
        self.assertEqual(read(c, (4, 1, 3)), (2, b"updated"))
        self.assertEqual(read(c, (4, 2)), (1, b"short"))
        self.assertEqual(save(c, (8,), b"new"), 1)
        self.assertEqual(read(c, (4, 1)), (1, b"short"))

    def test_record_validation(self):
        c, dest, other = self.pool(), self.pool(), self.pool(domain=b"b"*32)
        save(c, (1, 2), b"\0\0context")
        n, packet = read(c, (1, 2, 3), fn=export)
        self.assertEqual(n, 2)
        self.assertFalse(ingest(other, packet, len(packet)))
        for i in range(len(packet)):
            damaged = bytearray(packet)
            damaged[i] ^= 0x80
            self.assertFalse(ingest(dest, bytes(damaged), len(packet)), i)
            self.assertFalse(ingest(dest, packet, i))
        self.assertEqual(read(dest, (1, 2)), (0, b""))
        self.assertTrue(ingest(dest, packet, len(packet)))
        self.assertEqual(read(dest, (1, 2)), (2, b"\0\0context"))

    def test_reference(self):
        rng = random.Random(42)
        ref = OrderedDict()
        c = self.pool(7)
        for i in range(3000):
            k = tuple(rng.randrange(3) for _ in range(rng.randint(1, 7)))
            if rng.random() < .45:
                data = bytes([i % 256]) * rng.randint(1, 500)
                self.assertTrue(save(c, k, data))
                ref[k] = data
                ref.move_to_end(k)
                if len(ref) > 7:
                    ref.popitem(last=False)
            else:
                key = max((p for p in ref if k[:len(p)] == p), key=len, default=())
                self.assertEqual(read(c, k), (len(key), ref.get(key, b"")))
                if key:
                    ref.move_to_end(key)


if __name__ == "__main__":
    unittest.main()
