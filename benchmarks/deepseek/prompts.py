"""Use the vocabulary embedded in the verified GGUFs exactly once for all engines."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(sys.argv[1]) / "tools"))
from strata_tokenizer import Tokenizer

tok = Tokenizer.from_dir(Path(sys.argv[2]) / "tokenizer")
prompts = {
    "warmup": "List three tools a carpenter uses to repair a wooden door. Include one sentence about each.",
    "prose": "Explain why the sky is blue to a curious child. Use a simple example with sunlight and a glass of water, and then describe what changes at sunset.",
    "code": "Write a Python function that merges two sorted lists in linear time without calling sorted. Include the type hints and two test cases with duplicate numbers.",
}
cases = {}
for name, prompt in prompts.items():
    text = "<｜begin▁of▁sentence｜><｜User｜>" + prompt + "<｜Assistant｜></think>"
    ids = tok.encode(text, parse_special=True)
    if tok.decode(ids) != text or ids[0] != 0:
        raise SystemExit("tokenizer round trip or BOS failed")
    cases[name] = {"text": text, "ids": ids}
print(json.dumps(cases, indent=2, ensure_ascii=False))
