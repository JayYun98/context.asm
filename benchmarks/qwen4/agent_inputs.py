"""Export six cumulative inputs from pinned public agent histories, never execute them."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "calibration"))
from agent_replay import ROOT, SOURCES, trajectory


def inputs(raw):
    prompts = {}
    for sid, first, later in (
        ("matplotlib__matplotlib-13989", "A", "X"),
        ("mwaskom__seaborn-3069", "B", "Y"),
        ("pallets__flask-5014", "C", "Z"),
    ):
        messages = trajectory(raw, sid, SOURCES["eval"][sid], False)
        if [m["role"] for m in messages[:7]] != ["system", "user", "assistant",
                                                 "user", "assistant", "user", "assistant"]:
            raise ValueError(sid)
        for key, stop in ((first, 2), (later, 6)):
            prompts[key] = "".join(f'{m["role"]}\n{m["content"]}\n' for m in messages[:stop])
    return prompts


if __name__ == "__main__":
    print(json.dumps(inputs(ROOT / "raw"), sort_keys=True))
