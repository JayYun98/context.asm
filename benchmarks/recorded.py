"""Unpack reference inputs from local Git history, never from a live benchmark run."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ce926a2179e599ab393396ca5730c9d0c860ae46"
# Hash the normalized paths and contents, independent of Git's ZIP metadata.
CORPUS_BYTES = 2_040_172
CORPUS_SHA256 = "b8bb625a2885fd76a9088970eafdaae26517388d7118e9c0993c3252082f9a01"
INPUTS = {
    "cpu-v1": ("cpu-v1", ["*.json"]),
    "prompts": ("p21-p28", ["*.json", "*.gz", "runtime.sha256"]),
    "sessions": ("p29-p37/results", ["*.json*"]),
    "deepseek": ("4090-ds41/diagnostic-2026-12-20", ["offline.jsonl"]),
    "qwen4-baseline": ("2026-12-15-4090", [
        "native.jsonl", "long.jsonl", "trace.jsonl", "warm.jsonl", "*.gpu", "ultra-*.log", "code-*.log",
    ]),
    "qwen4": ("4090-p8/results", [
        "bench-*.log", "gate-*.log", "pressure.log", "bench-*.gpu", "*.ok",
        "environment.txt", "*-final.jsonl", "overlap.json", "*.csv",
    ]),
}


def ready(target):
    stamp = target / ".revision"
    if target.is_symlink() or stamp.is_symlink() or not stamp.is_file():
        return False
    expected = (REVISION + "\n").encode()
    if stamp.stat().st_size != len(expected) or stamp.read_bytes() != expected:
        return False
    remaining = CORPUS_BYTES
    digest = sha256()
    for path in sorted(target.rglob("*"), key=Path.as_posix):
        if path.is_symlink():
            return False
        if path == stamp or path.name == ".DS_Store" or path.is_dir():
            continue
        # A misplaced model in this directory should never be read into memory.
        remaining -= path.stat().st_size
        if not path.is_file() or remaining < 0:
            return False
        name = path.relative_to(target).as_posix().encode()
        digest.update(name + b"\0" + sha256(path.read_bytes()).digest())
    return remaining == 0 and digest.hexdigest() == CORPUS_SHA256


def main():
    target = ROOT / "build" / "recorded"
    if target.exists() or target.is_symlink():
        if ready(target):
            return
        raise SystemExit(f"Recorded inputs differ from the pinned snapshot. Move {target} aside and retry.")
    paths = [f"{folder}/{name}" for folder, names in INPUTS.values() for name in names]
    try:
        data = subprocess.check_output(
            ["git", "-c", "core.autocrlf=false", "archive", "--format=zip",
             f"{REVISION}:benchmarks", *paths], cwd=ROOT)
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise SystemExit(f"Use a Git checkout with history. For a shallow clone run: git fetch origin {REVISION}")
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "recorded"
        stage.mkdir()
        with ZipFile(BytesIO(data)) as archive:
            archive.extractall(tmp)
        for suite, (folder, _) in INPUTS.items():
            (Path(tmp) / folder).rename(stage / suite)
        (stage / "sessions/4090.json").rename(stage / "deepseek/4090.json")
        (stage / ".revision").write_text(REVISION + "\n")
        if not ready(stage):
            raise SystemExit("The extracted benchmark inputs do not match the pinned snapshot.")
        try:
            stage.rename(target)
        except OSError:
            if not ready(target):
                raise


if __name__ == "__main__":
    main()
