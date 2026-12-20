"""Two independent metadata replicas and real native CTXGET01 transfers."""
from contextlib import contextmanager, ExitStack
import socket
import tempfile
import threading
import unittest

from context_asm import Cache, Config
from context_asm.index import Directory, Location, Replica, _send

DOMAIN = bytes(range(32))
OPTIONS = Config(slots=4, page_bytes=4096, ram_bytes=65536, record_limit=65536, storage_bytes=131072)


class Distributed(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.peers = {"a": None, "b": None}
        self.now = 100
        self.nodes = []
        for _ in range(2):
            node = self.stack.enter_context(Replica(("127.0.0.1", 0), DOMAIN, self.peers,
                                                    clock=lambda: self.now))
            thread = threading.Thread(target=node.serve_forever, args=(0.01,))
            thread.start()
            self.stack.callback(thread.join)
            self.stack.callback(node.shutdown)
            self.nodes.append(node)
        self.addresses = [r.server_address for r in self.nodes]

    def cache(self, *entries):
        cache = self.stack.enter_context(Cache(DOMAIN, config=OPTIONS))
        for key, value in entries:
            cache.put(key, value)
        return cache

    def source(self, owner, entries, transport=None):
        sock = self.stack.enter_context(socket.create_server(("127.0.0.1", 0)))
        self.peers[owner] = sock.getsockname()
        sock.settimeout(3)
        errors = []

        def serve():
            try:
                with Cache(DOMAIN, config=OPTIONS) as cache:
                    for key, value in entries:
                        cache.put(key, value)
                    with sock.accept()[0] as conn:
                        if transport:
                            transport.serve(cache, conn.fileno())
                        else:
                            cache.serve(conn)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=serve)
        thread.start()
        self.stack.callback(self.assertFalse, errors)
        self.stack.callback(thread.join)

    def test_replication_and_withdrawal(self):
        directory = Directory(DOMAIN, self.addresses, self.peers)
        a = self.cache(([4], b"first"), ([4, 6], b"second"))
        self.assertEqual(directory.publish("a", a, ttl=10), 2)
        self.nodes[0].shutdown()
        self.nodes[0].server_close()
        self.assertEqual(directory.locate([4, 6, 7]), [Location(2, "a"), Location(1, "a")])
        self.assertEqual(directory.locate([4, 7], exact=True), [])
        self.assertEqual(directory.locate([4, 7]), [Location(1, "a")])
        self.assertEqual(directory.publish("b", a, ttl=1), 1)
        self.now += 1
        self.assertEqual(directory.locate([4]), [Location(1, "a")])
        self.assertEqual(directory.publish("a", None), 1)
        self.assertEqual(directory.locate([4]), [])
        self.assertEqual(directory.publish("a", a), 1)
        other = Directory(b"x" * 32, self.addresses, self.peers)
        self.assertEqual(other.locate([4]), [])
        with self.assertRaises(ValueError):
            other.publish("a", a)

    def test_stale_owner_and_persistence(self):
        key = (0, 7, 0xffffffff)
        payload = bytes(range(256)) * 41
        self.source("a", [((0,), b"short")])
        self.source("b", [(key, payload)])
        directory = Directory(DOMAIN, self.addresses, self.peers)
        for peer in self.peers:
            self.assertEqual(directory.publish(peer, self.cache((key, payload))), 2)
        with tempfile.TemporaryDirectory() as folder:
            with Cache(DOMAIN, folder, OPTIONS) as dest:
                hit = directory.fetch(dest, (*key, 6))
                self.assertEqual(hit, Location(3, "b"))
                self.assertIsNone(dest.match([0]))
                self.assertEqual(dest.match(key).payload, payload)
                dest.flush(key)
            with Cache(DOMAIN, folder, OPTIONS) as dest:
                self.assertEqual(dest.match(key).payload, payload)

    def test_exact_never_admits_a_shorter_record(self):
        self.source("a", [((1,), b"short")])
        index = Directory(DOMAIN, self.addresses, self.peers)
        index.publish("a", self.cache(((1, 2), b"old")))
        dest = self.cache(((4,), b"keep"))
        self.assertIsNone(index.fetch(dest, (1, 2), exact=True))
        self.assertIsNone(dest.match((1,)))
        self.assertEqual(dest.match([4]).payload, b"keep")

    def test_reject_partial_publication_and_incorrect_transfer(self):
        directory = Directory(DOMAIN, self.addresses[:1], self.peers)
        directory.publish("a", self.cache(((1, 2), b"good")))
        with socket.create_connection(self.addresses[0], timeout=2) as sock:
            _send(sock, ["CTXIDX01", DOMAIN.hex(), "replace",
                         ["a", 30, [[2, "0" * 64], [1, "invalid"]]]])
            self.assertEqual(sock.recv(1), b"")
        self.assertEqual(directory.locate([1, 2]), [Location(2, "a")])

        def wrong_length(cache, address, key, timeout):
            cache.put(key[:-1], b"wrong")
            return len(key)

        dest = self.cache()
        self.assertIsNone(directory.fetch(dest, (1, 2), transfer=wrong_length))
        self.assertIsNone(dest.match([1]))

    def test_optional_transport(self):
        from context_asm.rdma import Rdma

        @contextmanager
        def connect(address, timeout):
            with socket.create_connection(address, timeout) as sock:
                sock.setblocking(True)
                yield sock.fileno()

        transport = Rdma("build/rdma-work/libtest-stream.so", connect)
        key = (1, 2, 3)
        payload = b"large" * 4096
        self.source("b", [(key, payload)], transport)
        directory = Directory(DOMAIN, self.addresses, self.peers)
        directory.publish("b", self.cache((key, payload)))
        dest = self.cache()
        self.assertEqual(directory.fetch(dest, key, transfer=transport.fetch), Location(3, "b"))
        self.assertEqual(dest.match(key, exact=True).payload, payload)

    def test_replace_and_outage(self):
        index = Directory(DOMAIN, self.addresses, self.peers)
        index.publish("a", self.cache(((1,), b"old")))
        index.publish("a", self.cache(((2,), b"new")))
        self.assertFalse(index.locate([1]))
        for node in self.nodes:
            node.shutdown()
            node.server_close()
        self.assertFalse(index.locate([2]))
        self.assertEqual(index.publish("a", None), 0)


if __name__ == "__main__":
    unittest.main()
