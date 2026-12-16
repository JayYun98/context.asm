bits 64
default rel
%include "limits.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
section .data
usage: db 'Usage: ctx-peer serve|fetch|prefetch (fd 3: directory; fd 4: connected stream for peers)',10
       db 'stdin: 32-byte domain; fetch/prefetch append little-endian u32 IDs.',10
usage_len equ $-usage

section .bss
domain: resb 32
tokens: resd 1048576
extra: resb 1

section .text
extern cc_create, cc_bind, cc_serve, cc_fetch, cc_flush, cc_prefetch
global _start
_start:
    cmp qword [rsp],2
    jne .usage
    mov rsi,[rsp+16]
    mov ebx,1
    cmp dword [rsi],'serv'
    jne .fetch
    cmp word [rsi+4],'e'
    je .read
    jmp .usage
.fetch:
    inc ebx
    cmp dword [rsi],'fetc'
    jne .warm
    cmp word [rsi+4],'h'
    je .read
    jmp .usage
.warm:
    inc ebx
    cmp dword [rsi],'pref'
    jne .usage
    cmp dword [rsi+4],'etch'
    jne .usage
    cmp byte [rsi+8],0
    jne .usage
.read:
    lea rsi,[domain]
    mov edx,32+4194304+1
.next:
    xor edi,edi
    xor eax,eax
    syscall
    cmp rax,-4
    je .next
    test rax,rax
    js .error
    jz .eof
    add rsi,rax
    sub rdx,rax
    jnz .next
    jmp .usage
.eof:
    lea r13,[tokens]
    sub rsi,r13
    jb .usage
    test rsi,3
    jnz .usage
    mov r14,rsi
    shr r14,2
    cmp ebx,1
    jne .need_ids
    test r14,r14
    jnz .usage
    jmp .create
.need_ids:
    test r14,r14
    jz .usage
.create:
    sub rsp,144
    mov eax,5
    mov edi,3
    mov rsi,rsp
    syscall
    test rax,rax
    jnz .error
    mov eax,[rsp+24]
    and eax,0xf000
    cmp eax,0x4000
    jne .error
    mov edi,1
    mov esi,CC_RECORD_MAX           ; virtual reservation; pages fault in on use
    lea rdx,[domain]
    call cc_create
    test rax,rax
    jz .error
    mov r12,rax
    mov rdi,rax
    mov esi,3
    mov edx,8
    call cc_bind
    mov rdi,r12
    mov esi,4
    cmp ebx,1
    jne .client
    call cc_serve
    jmp .result
.client:
    cmp ebx,3
    je .prefetch
    mov rdx,r13
    mov rcx,r14
    call cc_fetch
    test rax,rax
    jle .result
    mov rdi,r12
    mov rsi,r13
    mov rdx,rax
    call cc_flush
    test rax,rax
    jnz .error
    jmp .ok
.prefetch:
    mov rsi,r13
    mov rdx,r14
    call cc_prefetch
.result:
    test rax,rax
    js .error
    jz .miss
.ok:
    xor edi,edi
    jmp .exit
.miss:
    mov edi,1
    jmp .exit
.usage:
    mov eax,1
    mov edi,2
    lea rsi,[usage]
    mov edx,usage_len
    syscall
.error:
    mov edi,2
.exit:
    mov eax,60
    syscall
