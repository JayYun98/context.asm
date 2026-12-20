"""Drive the optional llama.cpp worker. The session store stays engine independent."""
import json
import os
from pathlib import Path
import subprocess
import time

from .sessions import Checkpoint, LIMIT, Sessions


def _now():
    return time.monotonic_ns() // 1000


def _row(pipe):
    line = pipe.readline(2 << 20)
    if not line or not line.endswith(b"\n"):
        raise ValueError("decoder closed without a complete response")
    return json.loads(line)


def _program(binary):
    if binary is not None:
        return os.fspath(binary)
    local = Path(__file__).resolve().parents[3] / "build/ctx-llama"
    return os.environ.get("CTX_LLAMA") or (str(local) if local.is_file() else "ctx-llama")


def _recipe(context, seed, temperature, top_k, repeat, grammar):
    if not (type(context) is int and 64 <= context <= 131072
            and type(seed) is int and 0 <= seed < 2**32
            and type(top_k) is int and 0 < top_k <= 1 << 20
            and 0 <= temperature <= 10 and 0.01 <= repeat <= 100
            and isinstance(grammar, str) and len(grammar.encode()) <= 65536):
        raise ValueError("invalid context or sampling settings")
    return dict(ctx=context, seed=seed, temperature=temperature,
                top_k=top_k, repeat=repeat, grammar=grammar)


def generate(sessions: Sessions, name, model, *, steps, prompt=None, binary=None,
             context=None, seed=None, temperature=None, top_k=None, repeat=None, grammar=None,
             every=0, on_token=None, stop=None, save=True, timings=False):
    """None prompt continues a saved stream. A callback receives (position, id, bytes)."""
    if type(steps) is not int or not 0 < steps <= 131072 or type(every) is not int or every < 0:
        raise ValueError("expected positive steps and a nonnegative checkpoint interval")
    if not save and (every or prompt is None):
        raise ValueError("only uninterrupted controls may omit checkpointing")
    overrides = (context, seed, temperature, top_k, repeat, grammar)
    if prompt is None and any(v is not None for v in overrides):
        raise ValueError("resume uses the stored context and sampler")
    start = _now()
    with sessions.writer(name):
        req = {"steps": steps}
        state = b""
        current = sessions.list().get(name)
        if prompt is None:
            item = sessions.read(name)
            if item.meta["kind"] != "decode" or current["snapshot"]:
                raise ValueError("resume requires a writable decoder session")
            req.update(meta=item.meta, recipe=item.meta["recipe"], state_bytes=len(item.state))
            state = item.state
            first = len(item.meta["generated"])
        else:
            if current and "key" in current:
                raise ValueError("session name exists; use resume or another name")
            first = 0
            defaults = (512, 1, 0.0, 40, 1.0, "")
            req.update(prompt=prompt, recipe=_recipe(*(d if v is None else v for d, v in zip(defaults, overrides))))
        lookup = _now() - start
        sessions.start(name)
        ids = []
        text = bytearray()
        snapshots = []
        times = []
        previous = _now()
        result = {"lookup_us": lookup, "name": name, "from": first}
        with subprocess.Popen([_program(binary), "--session-engine", str(model)],
                              start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
            try:
                process.stdin.write(json.dumps(req, allow_nan=False).encode() + b"\n")
                process.stdin.write(state)
                process.stdin.flush()
                for i in range(steps):
                    row = _row(process.stdout)
                    now = _now()
                    ids.append(row["id"])
                    if timings:
                        times.append(row["elapsed_us"])
                    piece = bytes(row["piece"])
                    text.extend(piece)
                    pos = first + len(ids)
                    if not i:
                        for k in ("prompt_tokens", "load_us", "restored", "restore_us"):
                            result[k] = row[k]
                        result.update(first_wall_us=now - start, first_us=row["elapsed_us"])
                    if on_token:
                        on_token(pos, row["id"], piece)
                    if now - previous > 150000 or not i:
                        sessions.progress(name, pos)
                        previous = now
                    halt = sessions.stop_requested(name) or bool(stop and stop())
                    last = halt or i + 1 == steps
                    capture = save and (last or every and pos % every == 0)
                    if capture:
                        action = b"suspend" if last else b"snapshot"
                    else:
                        action = b"finish" if last else b"next"
                    before = _now()
                    process.stdin.write(action + b"\n")
                    process.stdin.flush()
                    if capture:
                        h = _row(process.stdout)
                        n = h["state_bytes"]
                        if type(n) is not int or not 0 < n < LIMIT:
                            raise ValueError("invalid serialized length")
                        data = process.stdout.read(n)
                        if (len(data) != n or len(h["meta"]["generated"]) != pos
                                or h["meta"]["generated"][first:] != ids):
                            raise ValueError("incomplete or mismatched capture")
                        admitted = sessions._save(name, Checkpoint(data, h["meta"]),
                                                  replace=bool(first or snapshots))
                        snapshots.append({**admitted, "save_us": _now() - before,
                                          "serialize_us": h["serialize_us"]})
                    if last:
                        break
                if process.wait(timeout=60):
                    raise ValueError("decoder failed")
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
        if snapshots:
            sessions.seal(name, snapshots[-1]["sha256"])
        elapsed = row["elapsed_us"] - result["first_us"]
        result.update(ids=ids, text=text.decode("utf-8", "replace"), interrupted=halt,
                      decode_us=elapsed, elapsed_us=row["elapsed_us"],
                      decode_tps=(len(ids) - 1) * 1e6 / elapsed if elapsed else None,
                      wall_us=_now() - start, captures=snapshots)
        if timings:
            result["token_us"] = times
        return result
