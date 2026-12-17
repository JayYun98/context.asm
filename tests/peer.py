"""Run the standalone NASM peer tools over a loopback TCP connection."""
import socket
import struct
import subprocess
import sys
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[1] / "build/ctx-peer"


def deadline(sock):
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, struct.pack("ll", 3, 0))
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, struct.pack("ll", 3, 0))


def transfer(source, destination, ns, token_bytes):
    # Preserve both inherited descriptors even when one starts at fd 3.
    launch = """
import os, sys
s = os.dup(int(sys.argv[1]))
os.dup2(s, 4, inheritable=True) if s != 4 else os.set_inheritable(4, True)
d = os.open(sys.argv[2], os.O_DIRECTORY)
os.dup2(d, 3, inheritable=True) if d != 3 else os.set_inheritable(3, True)
os.execv(sys.argv[4], ['ctx-peer', sys.argv[3]])
"""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        with socket.create_connection(listener.getsockname()) as conn:
            peer, _ = listener.accept()
            with peer:
                deadline(conn)
                deadline(peer)

                def start(sock, path, mode):
                    fd = sock.fileno()
                    return subprocess.Popen(
                        [sys.executable, "-c", launch, str(fd), path, mode, BRIDGE],
                        pass_fds=(fd,), stdin=subprocess.PIPE)

                with start(peer, source, "serve") as server, start(conn, destination, "fetch") as client:
                    server.stdin.write(ns)
                    server.stdin.close()
                    client.communicate(ns + token_bytes, timeout=6)
                    if client.returncode or server.wait(timeout=6):
                        raise AssertionError('ctx-peer transfer failed')
