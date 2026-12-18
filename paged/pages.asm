bits 64
default rel
section .note.GNU-stack noalloc noexec nowrite progbits
section .text

; Content index only. Every candidate must still match length and bytes.
; Two independent lanes keep the multiply chains short on large pages.
global pc_hash:hidden
pc_hash:
    mov rax,0x9e3779b185ebca87
    mov rdx,0xc2b2ae3d27d4eb4f
    mov rcx,rsi
    mov r8,0x100000001b3
    shr rcx,4
    jz .tail
.loop:
    xor rax,[rdi]
    xor rdx,[rdi+8]
    imul rax,r8
    imul rdx,r8
    add rdi,16
    dec rcx
    jnz .loop
.tail:
    rol rdx,29
    xor rax,rdx
    xor rax,rsi
    and esi,15
    jz .mix
.byte:
    movzx ecx,byte [rdi]
    xor rax,rcx
    imul rax,r8
    inc rdi
    dec esi
    jnz .byte
.mix:
    mov rdx,rax
    shr rdx,32
    xor rax,rdx
    mov rcx,0x9e3779b185ebca87
    imul rax,rcx
    mov rdx,rax
    shr rdx,29
    xor rax,rdx
    ret
