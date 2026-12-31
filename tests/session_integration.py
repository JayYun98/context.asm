"""Real worker, independent processes, a PTY, a hard crash and a live handoff."""
import json
import os
from pathlib import Path
import pty
import select
import signal
import subprocess
import sys
import tempfile
import termios
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings/python"))
from context_asm.sessions import Sessions
from context_asm.decode import generate

TOOL = [sys.executable, "-B", ROOT / "tools/ctx"]
MODEL = Path(sys.argv[1]).resolve()
N = 384
SETTINGS = [MODEL, "--tokens", str(N), "--prompt", "An unexpected visitor",
            "--seed", "1729", "--temperature", "0.7", "--repeat", "1.07"]


def call(*args, fail=False):
    p = subprocess.run([*TOOL, *args], capture_output=True, timeout=40)
    if fail:
        assert p.returncode and b"Traceback" not in p.stderr, p.stderr
        return
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def active(name, directory):
    p = subprocess.Popen([*TOOL, "run", *SETTINGS, "--session", name, "--every", "19", "--store", directory],
                         start_new_session=True, stdout=subprocess.PIPE)
    try:
        end = time.monotonic() + 30
        while time.monotonic() < end and p.poll() is None:
            if Sessions(directory).list().get(name, {}).get("tokens"):
                return p
            time.sleep(.01)
        raise RuntimeError("no periodic checkpoint")
    except BaseException:
        p.kill()
        p.wait()
        raise


def panel(directory):
    master, slave = pty.openpty()
    attrs = termios.tcgetattr(slave)
    with subprocess.Popen([*TOOL, "sessions", "--store", directory], stdin=slave, stdout=slave) as p:
        def expect(label):
            received = b""
            while label not in received:
                if not select.select([master], [], [], 3)[0]:
                    raise AssertionError(received[-300:])
                received += os.read(master, 4096)

        try:
            expect(b"paused")
            os.write(master, b"\r")
            expect(b"Selected")
            os.write(master, b"s")
            expect(b"snapshot ")
            os.write(master, b"b")
            expect(b"Created")
            os.write(master, b"q")
            assert not p.wait(timeout=5)
            assert termios.tcgetattr(slave) == attrs
        finally:
            p.kill()
            os.close(master)
            os.close(slave)
    rows = Sessions(directory).list()
    assert len(rows) == 3 and sum(r["snapshot"] for r in rows.values()) == 1


def test(root):
    a, b = root / "a", root / "b"
    control = call("run", *SETTINGS, "--session", "off", "--no-save", "--store", a)["ids"]
    assert len(control) == N
    with active("stream", a) as p:
        receipt = call("handoff", "stream", "--local", b, "--move", "--store", a)
        left = json.loads(p.communicate(timeout=10)[0])
        assert not p.returncode and left["interrupted"] and "stream" not in Sessions(a).list()
    split = len(left["ids"])
    assert 19 <= split < N and left["ids"] == control[:split]
    panel(b)
    assert call("verify-sessions", "--store", b) == dict(
        verified=True, heads=3, snapshots=1, generations=1, unreferenced=0)
    right = call("resume", "--model", MODEL, "--store", b, "--tokens", str(N - split))
    assert right["ids"] == control[split:] and right["restored"] == left["prompt_tokens"] + split - 1
    call("handoff", "stream", "--local", a, "--store", b)
    again = call("handoff", "stream", "--local", a, "--store", b)
    assert not again["sent_bytes"]
    print(json.dumps(dict(test="live move + terminal", matched=N, cut=split,
                          receipt=receipt, repeated=again["sent_bytes"])), flush=True)

    for sig, name in ((signal.SIGINT, "interrupt"), (signal.SIGKILL, "killed")):
        with active(name, a) as p:
            os.killpg(p.pid, sig)
            raw = p.communicate(timeout=10)[0]
            if sig == signal.SIGINT:
                assert not p.returncode and json.loads(raw)["interrupted"]
            else:
                assert p.returncode == -sig
        ids = Sessions(a).read(name).meta["generated"]
        if sig == signal.SIGKILL:
            assert len(ids) % 19 == 0
        resumed = call("resume", name, "--store", a, "--model", MODEL, "--tokens", str(N - len(ids)))
        assert ids + resumed["ids"] == control
        print(json.dumps(dict(test=name, matched=N, cut=len(ids))), flush=True)

    grammar = 'root ::= [a-z ]+'
    opts = dict(prompt="The alphabet", grammar=grammar, temperature=0.87, seed=318, repeat=1.1)
    store = Sessions(a)
    reference = generate(store, "g0", MODEL, steps=64, save=False, **opts)
    part = generate(store, "g1", MODEL, steps=23, **opts)
    try:
        generate(store, "g1", MODEL, steps=1, top_k=18)
        raise AssertionError("accepted changed sampler")
    except ValueError:
        pass
    if len(sys.argv) > 2:
        call("resume", "g1", "--store", a, "--model", sys.argv[2], "--tokens", "1", fail=True)
    rest = generate(store, "g1", MODEL, steps=41)
    assert part["ids"] + rest["ids"] == reference["ids"]
    print(json.dumps(dict(test="grammar + seeded penalties", matched=64, cut=23)), flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))
