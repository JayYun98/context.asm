"""Unpack reference inputs from local Git history, never from a live benchmark run."""
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ce926a2179e599ab393396ca5730c9d0c860ae46"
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
    return (stamp.is_file() and stamp.read_text().strip() == REVISION
            and all((target / suite).is_dir() for suite in INPUTS))


def main():
    target = ROOT / "build" / "recorded"
    if target.exists():
        if ready(target):
            return
        raise SystemExit(f"Move {target} aside before preparing the recorded inputs.")
    paths = [f"{folder}/{name}" for folder, names in INPUTS.values() for name in names]
    try:
        data = subprocess.check_output(
            ["git", "archive", "--format=zip", f"{REVISION}:benchmarks", *paths], cwd=ROOT)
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
        try:
            stage.rename(target)
        except OSError:
            if not ready(target):
                raise


if __name__ == "__main__":
    main()
