"""Exercise serial and threaded saves in the indexed overlap fixture."""
from pathlib import Path
import struct
import sys
import tempfile

from gpu_parity import run


def request(prompt, expected_hit, save, *, limited=False):
    cmd = ["sh", "-c", 'exec 4>"$1"; shift; exec "$@"', "audit", log, engine, "Indexed"]
    if limited:
        # Keep the audit writable but prevent the worker from adding a page.
        cmd = ["sh", "-ec", 'trap "" XFSZ; ulimit -f 2; exec "$@"', "limit", *cmd]
    [(count, hit, pieces)] = run(cmd, [prompt], 1, directory=store)
    if (count, hit) != (len(prompt), expected_hit):
        raise AssertionError((count, hit))
    events = [(kind, value) for _, kind, value in struct.iter_unpack("<IIq", log.read_bytes())
              if kind in (4, 5, 7)]
    if save is None:
        if events:
            raise AssertionError(events)
    else:
        if [kind for kind, _ in events] != [4, 5, 7] or events[1][1] != save:
            raise AssertionError(events)
        overlap = events[2][1]
        if not (overlap == -1 if save == 1 else 0 <= overlap <= events[0][1]):
            raise AssertionError(events)
    return pieces


engine = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(dir="build") as folder:
    store = Path(folder) / "store"
    store.mkdir()
    log = Path(folder) / "audit"
    request(b"abcd", 0, 1)
    index = store / "ctx.index"
    before = index.read_bytes()
    failed = request(b"abcdefgh!", 4, 0, limited=True)
    if index.read_bytes() != before:
        raise AssertionError("failed append changed the committed catalog")
    first = request(b"abcdefgh!", 4, 2)
    if failed != first:
        raise AssertionError("failed save changed inference")
    if request(b"abcdefgh!", 8, None) != first:
        raise AssertionError("restarted token differs")
