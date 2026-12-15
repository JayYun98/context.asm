bits 64
default rel
%include "scheduler_abi.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
section .text
extern cc_prefetch, cc_match
global ctx_plan, ctx_complete

; ctx_plan(arena, work, capacity, budget, chunk, bindings[arena.slots])
; Binding: cache*, immutable u32 *prompt, u64 prompt length. Null cache opts out.
ctx_plan:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rsi
    mov r13,r9
    call sb_plan
    mov r14,rax
    mov r15,rax
    test rax,rax
    jle .done
.row:
    cmp dword [r12+work.kind],SB_PREFILL
    jne .next
    cmp dword [r12+work.pos],0
    jne .next
    mov eax,[r12+work.slot]
    imul rax,24
    lea rbx,[r13+rax]
    mov rdi,[rbx]
    test rdi,rdi
    jz .next
    mov edx,[r12+work.count]
    cmp rdx,[rbx+16]
    ja .next
    mov rsi,[rbx+8]
    call cc_prefetch
.next:
    add r12,work_size
    dec r15
    jnz .row
.done:
    mov rax,r14
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ctx_complete(arena, work*, bindings, scratch, capacity)
; Only whole first rows with packed, complete token KV may bypass the executor.
; 1 = complete, 0 = execute normally, negative = stale/full scheduler error.
ctx_complete:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r14,rcx
    mov eax,[rsi+work.slot]
    cmp eax,[rdi+arena.slots]
    jae .stale
    imul r9,rax,seq_size
    add r9,[rdi+arena.rows]
    mov r10,[rsi+work.version]
    cmp [r9+seq.version],r10
    jne .stale
    cmp dword [rsi+work.kind],SB_PREFILL
    jne .miss
    cmp dword [rsi+work.pos],0
    jne .miss
    imul rax,24
    lea r15,[rdx+rax]
    mov rdi,[r15]
    test rdi,rdi
    jz .miss
    mov edx,[rsi+work.count]
    cmp rdx,[r15+16]
    ja .miss
    mov ebx,[r12+arena.stride]
    imul rbx,rdx
    cmp rbx,r8
    ja .miss
    mov rsi,[r15+8]
    call cc_match
    cmp eax,[r13+work.count]
    jne .miss
    cmp rdx,rbx
    jne .miss
    mov rdi,r12
    mov rsi,r13
    mov rdx,[r15+8]
    mov rcx,r14
    call sb_complete
    test rax,rax
    jnz .done
    inc eax
    jmp .done
.stale:
    mov rax,SB_INVALID
    jmp .done
.miss:
    xor eax,eax
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
