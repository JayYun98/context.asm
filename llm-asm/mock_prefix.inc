%define HEAD (8192*4)
%define VRAM_SIZE (24+64+HIST+HEAD)

section .data
nlinear: dq 1
%ifdef Q4_QSA
%define IDX_KK (8*37)
hdim: dq 256
gqa_shift: dq 3
q4_idx_topk: dq 2048
q4_idx_max_pools: dq MAX/4+64
q4_idx_state_bytes: dq (MAX+MAX/4+64)*256
idx_raw_va: dq raw,0
idx_pool_va: dq pooled,0
section .bss
raw: resb MAX*256
pooled: resb (MAX/4+64)*256
%endif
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
