"""Exercise a real local llama-server through its slot API, including process death."""
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def exercise(binary, model, root, port):
    slots = root / "slots"
    slots.mkdir(mode=0o700)
    directory = root / "sessions"
    options = ["--port", str(port), "--model", model, "--store", directory, "--slot-dir", slots]

    def command(action, *extra, fail=False):
        p = subprocess.run([sys.executable, "-B", ROOT / "tools/ctx", action, "story", *options, *extra],
                           capture_output=True, timeout=30)
        if fail:
            assert p.returncode and b"incompatible" in p.stderr, p.stderr
            return
        assert not p.returncode, p.stderr
        return json.loads(p.stdout)

    def request(path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            c.request("GET" if body is None else "POST", path, json.dumps(body) if body is not None else None,
                      {"Content-Type": "application/json"})
            r = c.getresponse()
            raw = r.read()
            if r.status != 200:
                raise ConnectionError(raw[:200])
            return json.loads(raw)
        finally:
            c.close()

    @contextmanager
    def running():
        env = os.environ.copy()
        if os.getenv("SERVER_LIBRARY_PATH"):
            env["LD_LIBRARY_PATH"] = os.environ["SERVER_LIBRARY_PATH"]
        with subprocess.Popen([binary, "-m", model, "--port", str(port), "--host", "127.0.0.1",
                               "--slot-save-path", slots, "-np", "1", "-t", "1", "-c", "512", "--no-warmup"],
                              env=env, stdout=subprocess.DEVNULL) as server:
            try:
                for _ in range(200):
                    if server.poll() is not None:
                        raise RuntimeError("llama-server failed")
                    try:
                        request("/health")
                        break
                    except OSError:
                        time.sleep(.05)
                else:
                    raise RuntimeError("llama-server not ready")
                yield
            finally:
                server.kill()
                server.wait()

    def generate(prompt, n):
        return request("/completion", dict(id_slot=0, prompt=prompt, n_predict=n, temperature=0,
                                           ignore_eos=True, cache_prompt=True, return_tokens=True))

    prompt = "Once upon a time I saw a blue horse by the river. Its name was"
    with running():
        ref = generate(prompt, 48)
        request("/slots/0?action=erase", {})
        a = generate(prompt, 17)
        saved = command("slot-save")
        assert not list(slots.iterdir())
        tokens = request("/tokenize", dict(content=prompt, add_special=True))["tokens"]
    with running():
        command("slot-restore", "--config", "different", fail=True)
        loaded = command("slot-restore")
        assert not list(slots.iterdir()) and saved["tokens"] == loaded["tokens"]
        b = generate(tokens + a["tokens"], 31)
        assert len(ref["tokens"]) == 48 and a["tokens"] + b["tokens"] == ref["tokens"]
        assert b["timings"]["cache_n"] == loaded["tokens"], b["timings"]
        print(json.dumps(dict(saved=saved["tokens"], restored=loaded, reused=b["timings"]["cache_n"],
                              uninterrupted=ref["tokens"], split=a["tokens"] + b["tokens"])))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        exercise(sys.argv[1], Path(sys.argv[2]).resolve(), Path(tmp), port)
