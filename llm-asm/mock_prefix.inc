%define HEAD (8192*4)
%define VRAM_SIZE (24+64+HIST+HEAD)

section .data
nlinear: dq 1
section .bss
q4_has_indexer: resb 1
kq_gemm_off: resb 1
fail_vram: resb 1
mtp_has_R: resb 1
mtp_verify_snap: resb 1
mtp_q_head: resd 1
mtp_q_tail: resd 1
mtp_pos: resq 1
mtp_draft_rounds: resq 1
mtp_draft_acc: resq 1
qmd_pool: resq 1
target_pool: resq 1
forwarded: resq 1
head_in: resq 1
head: resb HEAD
vram: resb VRAM_SIZE*2
allocations: resd 1

section .text
alloc_vram:
    cmp byte [fail_vram],0
    jne .done
    cmp rdi,VRAM_SIZE
    jne bad_shape
    mov eax,[allocations]
    cmp eax,2
    jae bad_shape
    inc dword [allocations]
    imul eax,VRAM_SIZE
    add eax,vram
.done:
    ret

emit_vram_copy:
    mov ecx,edx
    rep movsd
    ret
