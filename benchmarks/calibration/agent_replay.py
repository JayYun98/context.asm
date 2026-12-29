"""Prepare the fixed public mini-SWE-agent split for calibrate.py --sessions."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from calibrate import session_split, workload

ROOT = Path(__file__).resolve().parents[2] / "build" / "agent-replay"
URL = ("https://swe-bench-submissions.s3.amazonaws.com/bash-only/"
       "20250726_mini-v1.0.0_gpt-4.1-2025-04-14/trajs")
SOURCES = {
    "train": {
        "astropy__astropy-12907": "dc0cfec7c0fa9c959c93b4aa1bd8da27f52a1af90d35829c9eca927b7daa12f5",
    },
    "eval": {
        "django__django-10097": "cf8842fd6e8eb57389bf577aa08ac16476e780a67e688d42745809cf1d876ab7",
        "matplotlib__matplotlib-13989": "aa1dbafb49d9cfa2c2e8bdbe5f89d0bfc556559affbe7218cede77ac6460adea",
        "mwaskom__seaborn-3069": "0db7c8ae9f667a20bb633d26dff2d4ea042216ce9aaac1628cf3847f5b364c38",
        "pallets__flask-5014": "5b7251648d578a8ac526240c1ab87aaa1803e97c90ad6002cdb993a8171616ba",
        "psf__requests-1142": "35ee6cbe84fd32fe673a5f38129e99667f886403ec9c847a931770f8ab819bcf",
    },
}


def trajectory(raw, sid, expected, fetch):
    path = raw / f"{sid}.traj.json"
    download = fetch and not path.exists()
    if download:
        data = subprocess.check_output([
            "curl", "-q", "-fsS", "--max-time", "60", "--max-filesize", "4194304",
            f"{URL}/{sid}/{path.name}",
        ])
    else:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{sid}: raw SHA-256 mismatch")
    record = json.loads(data)
    if record["instance_id"] != sid:
        raise ValueError(f"{sid}: unexpected instance")
    if download:
        path.write_bytes(data)
    return record["messages"]


def excerpt(message, start, end, limit):
    _, found, rest = message["content"].partition(start)
    text, closed, _ = rest.partition(end)
    if not found or not closed:
        raise ValueError("missing trajectory delimiters")
    return " ".join(text.split()).encode()[:limit].decode("utf-8", "ignore").rstrip()


def project(messages):
    # Six requests end immediately before the first six assistant messages.
    roles = ["system", "user", "assistant"] + ["user", "assistant"] * 5
    if [m["role"] for m in messages[:len(roles)]] != roles:
        raise ValueError("expected six alternating requests")
    prompt = excerpt(messages[1], "<pr_description>", "</pr_description>", 220)
    prompts = {"q1": prompt}
    for i in range(2, 12, 2):
        command = excerpt(messages[i], "```bash", "```", 23)
        output = excerpt(messages[i + 1], "<output>", "</output>", 23)
        prompt += f" $ {command} > {output}"
        prompts[f"q{i // 2 + 1}"] = prompt
    return {"origin": "recorded", "prompts": prompts, "workers": [[{"id": k} for k in prompts]]}


def stress(evaluation):
    # Branch from the first held-out project, then compete for three slots.
    first, *others = evaluation.values()
    q = first["prompts"]
    prompts = {"base": q["q3"], "skip": q["q4"], "original": q["q5"],
               "edit": q["q3"] + " $ git status --short", "extend": q["q6"]}
    before = [{"id": "base"}, {"id": "skip", "cancel": "before"},
              {"id": "original"}, {"id": "edit", "cancel": "late"}]
    after = [{"id": "edit"}]
    for i, spec in enumerate(others, 1):
        key = f"other{i}"
        prompts[key] = spec["prompts"]["q5"]
        after.append({"id": key})
    after.extend([{"id": "original"}, {"id": "extend"}])
    return {"origin": "synthetic", "prompts": prompts, "workers": [before, after]}


def prepare(root, fetch=False):
    raw = root / "raw"
    replay = root / "replay"
    raw.mkdir(parents=True, exist_ok=True)
    replay.mkdir(exist_ok=True)
    split = {}
    for group, sources in SOURCES.items():
        split[group] = {}
        for sid, expected in sources.items():
            trace = project(trajectory(raw, sid, expected, fetch))
            path = replay / f"{sid}.trace"
            path.write_text(json.dumps(trace, indent=2) + "\n", encoding="ascii")
            split[group][sid] = path.name
    manifest = replay / "split.json"
    manifest.write_text(json.dumps(split, indent=2) + "\n", encoding="ascii")
    sessions = session_split(manifest)
    path = root / "stress.trace"
    path.write_text(json.dumps(stress(sessions["eval"]), indent=2) + "\n", encoding="ascii")
    workload(path)
    return manifest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fetch", action="store_true", help="download missing public trajectories")
    args = cli.parse_args()
    try:
        print(prepare(ROOT, args.fetch))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        cli.error(str(error))
