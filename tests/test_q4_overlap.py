"""Exercise serial and threaded saves in the indexed overlap fixture."""
from pathlib import Path
import struct
import sys
import tempfile

from gpu_parity import run


def request(prompt, expected_hit, save, *, suffix=0, limited=False, fixture="Indexed"):
    cmd = ["sh", "-c", 'exec 4>"$1"; shift; exec "$@"', "audit", log, engine, fixture]
    if limited:
        # Keep the audit writable but prevent adding a page.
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
        if not (overlap == -1 if suffix < minimum else 0 <= overlap <= events[0][1]):
            raise AssertionError((suffix, minimum, events))
    return pieces


engine = Path(sys.argv[1]).resolve()
minimum = int(sys.argv[2]) if len(sys.argv) > 2 else 1
with tempfile.TemporaryDirectory(dir="build") as folder:
    log = Path(folder) / "audit"
    for suffix in range(1, 5):
        store = Path(folder) / str(suffix)
        store.mkdir()
        request(b"abcd", 0, 1)
        index = store / "ctx.index"
        before = index.read_bytes()
        prompt = b"abcdefgh" + b"!" * suffix
        failed = request(prompt, 4, 0, suffix=suffix, limited=True)
        if index.read_bytes() != before:
            raise AssertionError("failed append changed the committed catalog")
        first = request(prompt, 4, 2, suffix=suffix)
        if failed != first:
            raise AssertionError("failed save changed inference")
        if request(prompt, 8, None) != first:
            raise AssertionError("restarted token differs")

    # Historical switch/coding suffixes, plus the edges of the configured rule.
    lengths = {2, 6, 46, 94, 187, 248, 338, 461, 476, 512}
    lengths.update(n for n in (minimum - 1, minimum, minimum + 1) if 1 <= n <= 512)
    for suffix in sorted(lengths):
        store = Path(folder) / f"chunk-{suffix}"
        store.mkdir()
        prompt = b"x" * 512 + b"!" * suffix
        first = request(prompt, 0, 1, suffix=suffix, fixture="LargeCut")
        if request(prompt, 512, None, fixture="LargeCut") != first:
            raise AssertionError(("restarted token differs", suffix))
