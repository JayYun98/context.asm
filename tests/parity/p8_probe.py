"""Cold native SM86/89 Qwen4 A/B/A probe. Run from the context.asm root:

python3 -B tests/parity/p8_probe.py main.gguf ple.gguf --gpu 0
Repeat with --warm or --a 166 --b 270, and --a 4010 --b 4010 --tokens 24.
Add --values --tokens 4 to compare last-row residuals and full logits bitwise.
Extra DMA synchronizes the device; always retest without --values.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "llm-asm/build/upstream/00-engine/kernels/sm86/qwen35-moe"
sys.path.insert(0, str(ROOT / "tests"))
from gpu_parity import run


def prompt(tag, repeats):
    """Byte-identical to the 2026-12-15-4090 native workload."""
    return (b"<|im_start|>user\n" + tag.encode() +
            b": Write a long story including every color from this list. " +
            b"red blue green yellow " * repeats +
            b"\nWrite at least 500 words.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def build(tmp, objects, values):
    engine = objects.parent
    if (objects / "sass.flags").read_text().strip():
        raise ValueError("expected default SM86/89 build")
    abi = (engine / "serve_abi.inc").read_text()
    hook = ".have_tok:\n"
    if abi.count(hook) != 1:
        raise ValueError("ABI hook changed")
    abi = abi.replace(hook, hook + "    call p8_token\n")
    if values:
        chat = (engine / "host_chat.asm").read_text()
        point = "    call forward\n    mov rax,[chunk_sz]"
        if chat.count(point) != 1:
            raise ValueError("prefill hook changed")
        (tmp / "host_chat.asm").write_text(chat.replace(point, """    call forward
    mov rsi,[head_in]
    mov rdx,[dim]
    cmp byte [is_qwen4],0
    cmovne rdx,[hc_dim]
    mov eax,-1
    call p8_record
    mov rax,[chunk_sz]"""))
    abi += """
p8_token:
    mov eax,[abi_pending_tok]
    xor edx,edx
"""
    if values:
        abi += """
    mov rsi,[logits]
    mov rdx,[vocab]
"""
    abi += """
p8_record:
    shl rdx,2
    push rsi
    push rdx
    push rax
    push qword [position]
    push qword [abi_req_id]
    mov edi,2
    mov rsi,rsp
    mov edx,32
    call sys_write_all
    add rsp,24
    pop rdx
    pop rsi
    test rdx,rdx
    jz .done
    push rdx
    mov rdi,[stage]
    call gpu_dma_copy
    pop rdx
    mov rsi,[stage]
    mov edi,2
    jmp sys_write_all
.done:
    ret
"""
    (tmp / "serve_abi.inc").write_text(abi)
    includes = [tmp, ROOT / "llm-asm", engine, objects, engine / "../../../runtime/http-server",
                engine / "../dense", engine / "../../../../shared"]
    subprocess.run(["nasm", "-Werror", "-felf64", "-DQ4_DISK", *(f"-I{p}/" for p in includes),
                    engine / "main.asm", "-o", tmp / "main.o"], cwd=tmp, check=True)
    deps = ["kernels", "nvrm", "math", "syscalls", "tokenizer", "pretok"]
    exe = tmp / "probe"
    subprocess.run(["ld", "-static", "-nostdlib", "-z", "noexecstack", "-o", exe, tmp / "main.o",
                    *(objects / (d + ".o") for d in deps), ROOT / "build/context.o"], check=True)
    return exe

def inspect(trace, rows, values):
    records = [[] for _ in rows]
    trace.seek(0)
    while header := trace.read(32):
        request, pos, token, size = struct.unpack("<QQQQ", header)
        if not 1 <= request <= len(rows) or size > 16 << 20 or bool(size) != values:
            raise ValueError("bad record; check engine stderr and build flags")
        data = trace.read(size)
        if len(data) != size:
            raise ValueError("truncated GPU readback")
        kind = "head" if token == 0xffffffff else "logits"
        digest = hashlib.sha256(data).hexdigest() if size else None
        records[request - 1].append((kind, pos, token, digest))
    for i, ((count, hit, pieces), group) in enumerate(zip(rows, records), 1):
        ids = [token for kind, _, token, _ in group if kind == "logits"]
        if hit or len(ids) not in (len(pieces), len(pieces) + 1):
            raise ValueError(("unexpected cache hit or ID count", i, count, hit, len(ids)))
        if values and [p for k, p, _, _ in group if k == "head"] != [*range(512, count, 512), count]:
            raise ValueError(("unexpected prefill chunks", i))
        print(json.dumps(dict(request=i, prompt=count, ids=ids)))
    left, right = records[-3], records[-1]
    for a, b in zip(left, right):
        if a != b:
            raise SystemExit(f"first differing record (kind, position, ID or sentinel, sha256): {a} vs {b}")
    if left != right or rows[-3] != rows[-1]:
        raise SystemExit("A/A length or ABI piece mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("ple")
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--objects", type=Path, default=ENGINE / "build-disk")
    parser.add_argument("--a", type=int, default=270)
    parser.add_argument("--b", type=int, default=270)
    parser.add_argument("--tokens", type=int, default=100)
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--values", action="store_true")
    args = parser.parse_args()
    if min(args.a, args.b, args.tokens) < 1:
        parser.error("repeat counts and token limit must be positive")
    a = prompt("A", args.a)
    prompts = ([prompt("warm", 5)] if args.warm else []) + [a, prompt("B", args.b), a]
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as trace:
        exe = build(Path(tmp), args.objects.resolve(), args.values)
        cmd = [exe, "-m", args.model, "--ple-gguf", args.ple, "--gpu", args.gpu, "--no-mtp",
               "--kv-fp16", "--max-seq", "32768", "--prefill-chunk", "512", "--serve-abi"]
        saved = os.dup(2)
        try:
            os.dup2(trace.fileno(), 2)
            rows = run(cmd, prompts, args.tokens)
        finally:
            os.dup2(saved, 2)
            os.close(saved)
        inspect(trace, rows, args.values)


if __name__ == "__main__":
    main()
