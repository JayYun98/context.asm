; int cc_ds41_read(fd, dst, length, offset, required)
; Direct reads round the end up to a page. EOF is legal only in the padding.
bits 64
default rel
section .text
global cc_ds41_read
cc_ds41_read:
    mov r10, rcx
    test r8, r8
    jz .short
    cmp r8, rdx
    ja .short
.next:
    mov eax, 17                     ; Linux x86-64 pread64
    syscall
    cmp rax, -4                     ; EINTR
    je .next
    test rax, rax
    jle .short
    cmp rax, r8
    jae .done
    sub r8, rax
    sub rdx, rax
    add rsi, rax
    add r10, rax
    jmp .next
.done:
    mov eax, 1
    ret
.short:
    xor eax, eax
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
