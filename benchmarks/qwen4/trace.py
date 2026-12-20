"""Create trace includes beside the benchmark binaries in a scratch directory."""
from pathlib import Path
import sys

engine=Path(sys.argv[1]).resolve()
if engine == Path.cwd() or (Path.cwd() / "main.asm").exists():
 raise SystemExit("Run in an isolated build directory")
def patch(file,old,new):
 data=(engine/file).read_text()
 if data.count(old) != 1:
  raise ValueError("Unexpected trace hook in " + file)
 Path(file).write_text(data.replace(old,new))
patch("context_q4.inc","    mov edi,1\n    call q4_transfer","""    mov edi,1
    call q4_transfer
    mov r12,rax
    cmp rax,1<<30
    ja bad_shape
    mov rsi,[q4_host]
    add rsi,Q4_HEADER
    mov rdi,shadow
    lea rcx,[r12-Q4_HEADER]
    rep movsb
    mov rdi,[q4_host]
    add rdi,Q4_HEADER
    lea rcx,[r12-Q4_HEADER]
    mov al,0xa5
    rep stosb
    xor edi,edi
    mov rsi,[q4_host]
    mov rsi,[rsi]
    call q4_transfer
    cmp r12,rax
    jne bad_shape
    mov rsi,[q4_host]
    add rsi,Q4_HEADER
    mov rdi,shadow
    lea rcx,[r12-Q4_HEADER]
    repe cmpsb
    jne bad_shape
    lea rax,[r12-Q4_HEADER]
    neg eax
    call record_word""")
patch("serve_abi.inc",".no_hist:\n    mov     edi, eax",".no_hist:\n    call record_word\n    mov     edi, eax")
with open("context_q4.inc","a") as f:
 f.write("""
section .bss
shadow: resb 1 << 30
section .text
record_word:
    push rax
    mov eax,1
    mov edi,2
    mov rsi,rsp
    mov edx,4
    syscall
    cmp rax,4
    jne bad_shape
    pop rax
    ret
""")
