"""Unpack reference inputs from local Git history, never from a live benchmark run."""
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "ce926a2179e599ab393396ca5730c9d0c860ae46"
INPUTS = (
    "2026-12-15-4090/*.jsonl", "2026-12-15-4090/*.gpu",
    "2026-12-15-4090/ultra-*.log", "2026-12-15-4090/code-*.log",
    "4090-p8/results/bench-*.log", "4090-p8/results/gate-*.log", "4090-p8/results/pressure.log",
    "4090-p8/results/bench-*.gpu", "4090-p8/results/*.ok", "4090-p8/results/environment.txt",
    "4090-p8/results/*-final.jsonl", "4090-p8/results/overlap.json", "4090-p8/results/*.csv",
    "cpu-v1/*.json", "p21-p28/*.json", "p21-p28/*.gz", "p21-p28/runtime.sha256",
    "p29-p37/results/*.json*",
)


def ready(target):
    stamp = target / ".revision"
    return stamp.is_file() and stamp.read_text().strip() == REVISION


def main():
    target = ROOT / "build" / "recorded"
    if target.exists():
        if ready(target):
            return
        raise SystemExit(f"Move {target} aside before preparing the recorded inputs.")
    try:
        data = subprocess.check_output(
            ["git", "archive", "--format=zip", f"{REVISION}:benchmarks", *INPUTS], cwd=ROOT)
    except (FileNotFoundError, subprocess.CalledProcessError):
        raise SystemExit(f"Use a Git checkout with history. For a shallow clone run: git fetch origin {REVISION}")
    target.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "recorded"
        with ZipFile(BytesIO(data)) as archive:
            archive.extractall(stage)
        (stage / ".revision").write_text(REVISION + "\n")
        try:
            stage.rename(target)
        except OSError:
            if not ready(target):
                raise


if __name__ == "__main__":
    main()
