"""Exercise a real model through a Linux cache and macOS Metal over local pipes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def linux(args):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "llama-cpp"))
    from test_restart import A

    def infer(folder):
        proc = subprocess.run([args.binary, args.model, str(folder), "64", "metal-check"],
                              input=A + "\n", text=True, stdout=subprocess.PIPE,
                              env={k: v for k, v in os.environ.items() if not k.startswith("CTX_")},
                              check=True, timeout=180)
        return json.loads(proc.stdout)

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        reference = infer("-")
        capture = infer(root / "original")
        record, = (root / "original").glob("ctx-*")
        (root / "paged").mkdir()
        (root / "restored").mkdir()
        subprocess.run(["build/metal-roundtrip", record, root / "paged",
                        root / "restored" / record.name], check=True, timeout=180)
        replay = infer(root / "restored")
        if ([reference["source"], capture["source"], replay["source"]] != ["off", "cold", "file"]
                or len(reference["ids"]) != 64
                or replay["reused"] != reference.get("target", reference["prompt_tokens"] - 1)
                or not reference["ids"] == capture["ids"] == replay["ids"]):
            raise RuntimeError("expected an exact 64-token restart after a verified device read")
        print(json.dumps({"gguf": Path(args.model).name, "ids": reference["ids"],
                          "record_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
                          "reused": replay["reused"], "equal": True}), file=sys.stderr, flush=True)


def mac(args):
    cmd = ["docker", "exec", "-i", "-w", args.repo, args.container, "python3", "-B",
           "tests/metal/replay.py", "--linux", args.binary, args.model]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as core:
        try:
            with subprocess.Popen([args.blit], stdin=core.stdout, stdout=core.stdin) as blit:
                core.stdout.close()
                core.stdin.close()
                try:
                    status = core.wait(timeout=780)
                    device_status = blit.wait(timeout=10)
                    if status or device_status:
                        raise RuntimeError(f"Linux exit {status}, Metal exit {device_status}")
                finally:
                    if blit.poll() is None:
                        blit.kill()
        finally:
            if core.poll() is None:
                core.kill()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("model")
    parser.add_argument("--linux", action="store_true")
    parser.add_argument("--repo", default="/work/repo")
    parser.add_argument("--container")
    parser.add_argument("--blit", default="build/metal/metal-blit")
    opts = parser.parse_args()
    if not opts.linux and not opts.container:
        parser.error("provide --container with the Linux test container name")
    (linux if opts.linux else mac)(opts)
