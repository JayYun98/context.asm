from pathlib import Path
engine=Path("../../llm-asm/build/upstream/00-engine/kernels/sm86/qwen35-moe")
def patch(file,old,new):
 data=(engine/file).read_text()
 assert data.count(old)==1
 Path(file).write_text(data.replace(old,new))
patch("context_q4.inc","    mov edi,1\n    call q4_transfer","""    mov edi,1
    call q4_transfer
    mov r12,rax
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
shadow: resb Q4_RECORD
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
