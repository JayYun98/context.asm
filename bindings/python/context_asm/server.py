"""Bridge one idle llama-server slot to a named checkpoint on the same host."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import stat
from urllib.parse import urlencode

from .sessions import Checkpoint, LIMIT, _json, digest


def _sha(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


class Slots:
    def __init__(self, sessions, directory, model, *, port=8080, slot=0, config=""):
        self.sessions = sessions
        self.root = Path(directory)
        st = self.root.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise ValueError("use a private --slot-save-path directory (0700)")
        if type(port) is not int or not 1 <= port <= 65535 or type(slot) is not int or slot < 0:
            raise ValueError("invalid server port or slot")
        self.port, self.slot, self.config = port, slot, config
        self.model = Path(model).resolve(strict=True)

    def _request(self, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        try:
            conn.request("GET" if body is None else "POST", path, None if body is None else _json(body),
                         headers={"Content-Type": "application/json"})
            res = conn.getresponse()
            raw = res.read((2 << 20) + 1)
            if res.status != 200 or len(raw) > (2 << 20):
                raise ValueError(f"llama-server rejected {path} (HTTP {res.status})")
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("expected a llama-server response")
            return data
        except http.client.HTTPException as e:
            raise ValueError("invalid llama-server response") from e
        finally:
            conn.close()

    def _profile(self):
        props = self._request("/props")
        model = Path(props.get("model_path", ""))
        options = props.get("default_generation_settings", {})
        if (not model.is_absolute() or not model.samefile(self.model) or not props.get("build_info")
                or not options.get("n_ctx") or not self.slot < props.get("total_slots", 0)):
            raise ValueError("use the same absolute GGUF path and a configured slot")
        return digest(_json(dict(model=_sha(self.model), build=props["build_info"],
                                 slots=props["total_slots"], type=props.get("model_ftype"),
                                 context=options["n_ctx"], configuration=self.config)))

    def _exchange(self, path, action):
        data = self._request(f"/slots/{self.slot}?" + urlencode({"action": action}), {"filename": path.name})
        keys = ("n_saved", "n_written") if action == "save" else ("n_restored", "n_read")
        tokens, size = (data.get(key) for key in keys)
        if (data.get("id_slot") != self.slot or data.get("filename") != path.name
                or type(tokens) is not int or tokens <= 0 or type(size) is not int
                or not 0 < size < LIMIT or path.lstat().st_size != size):
            raise ValueError("slot transfer did not confirm all bytes and tokens")
        return tokens, size

    def save(self, name, *, replace=False):
        with self.sessions.writer(name):
            profile = self._profile()
            path = self.root / ("ctx-" + os.urandom(16).hex() + ".bin")
            try:
                tokens, size = self._exchange(path, "save")
                with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as f:
                    state = f.read(size + 1)
                if len(state) != size:
                    raise ValueError("incomplete slot file")
                meta = dict(kind="slot", profile=profile, tokens=tokens)
                return self.sessions._save(name, Checkpoint(state, meta), replace=replace)
            finally:
                path.unlink(missing_ok=True)

    def restore(self, name):
        item = self.sessions.read(name)
        if item.meta["kind"] != "slot" or item.meta["profile"] != self._profile():
            raise ValueError("incompatible model, build or slot configuration")
        path = self.root / ("ctx-" + os.urandom(16).hex() + ".bin")
        try:
            with path.open("xb") as f:
                f.write(item.state)
            tokens, size = self._exchange(path, "restore")
            if tokens != item.meta["tokens"] or size != len(item.state):
                raise ValueError("incomplete slot restore")
            return dict(name=name, tokens=tokens, bytes=size, slot=self.slot)
        finally:
            path.unlink(missing_ok=True)
