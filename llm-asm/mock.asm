; Real patched ABI loop and context core, byte tokenizer and in-memory GPU.
bits 64
%define QKV 16
%define LARGE (128 << 20)
%define HIST (8192*9*4)
%ifdef SERVE_PREFIX
%define MAX 4096
%include "mock_prefix.inc"
%else
%define MAX 32
%endif
section .data
is_qwen4: db 1
mtp_disabled: db 1
mtp_ready: db 0
kv_half: db 1
use_imma: db 1
ple_table_base: dq 1
dim: dq 2048
hc_dim: dq 8192
nlayer: dq 2
kvwidth: dq 4
kv_bytes: dq MAX*8
max_seq: dq MAX
prefill_limit: dq 4
conv_bytes: dq 24
ssm_bytes: dq 64
state_ptrs: dq keys,values,conv,ssm
s_ple_hist: dq hist
tok_end: dd -1
section .bss
layers: resb 2*320
text_ids: resd 131072
sample_history: resd MAX
temperature: resd 1
stage: resb LARGE + (512 << 10)
stage_end:
no_snapshot: resb 1
fail_alloc: resb 1
trace_state: resb 1
alignb 8
position: resq 1
ple_prev: resd 2
device_state:
keys: resb MAX*16+1
values: resb MAX*16+1
conv: resb 24
hist: resb HIST
ssm: resb LARGE
section .text
global _start
_start:
    mov qword [layers+320+QKV],1
    mov byte [q4_enabled],1
%ifdef SERVE_PREFIX
%ifdef Q4_REGIONS
    cmp qword [rsp],8
    jne .unpriced
    lea rdi,[rsp+24]
    call q4_read_costs
    test eax,eax
    jz bad_shape
    mov byte [q4_priced],1
.unpriced:
%endif
%endif
    cmp qword [rsp],1
    je serve_abi_loop
    cmp qword [rsp],3
    jne .mode
    mov rax,[rsp+24]
    cmp byte [rax],'t'
    sete [trace_state]
.mode:
    mov rax,[rsp+16]
    mov al,[rax]
%ifdef SERVE_PREFIX
    cmp al,'H'
    jne .not_host
    mov byte [q4_enabled],2
.not_host:
    cmp al,'V'
    jne .not_vram
    mov byte [q4_enabled],3
.not_vram:
    cmp al,'q'
    sete [q4_has_indexer]
%ifdef Q4_QSA
    ; Same host-only cut and suffix range as the real suffix sweep.
    cmp al,'L'
    jne .short_cut
    mov byte [q4_enabled],2
    mov qword [prefill_limit],512
    jmp .index
.short_cut:
%ifndef Q4_AUDIT
    cmp al,'M'
    jne .not_index_mtp
    mov byte [mtp_ready],1
    jmp .index
.not_index_mtp:
    cmp al,'N'
    sete [no_snapshot]
    je .index
    cmp al,'I'
    je .index
    cmp al,'U'
    jne .index_done
    mov qword [prefill_limit],2
%endif
.index:
    mov byte [q4_has_indexer],1
    mov qword [layers+IDX_KK],1
.index_done:
%endif
    cmp al,'v'
    sete [fail_vram]
    cmp al,'k'
    sete [kq_gemm_off]
    cmp al,'n'
    setne [mtp_disabled]
%endif
    cmp al,'d'
    jne .mtp
    mov byte [q4_enabled],0
.mtp:
    cmp al,'m'
    jne .fp32
    mov byte [mtp_ready],1
.fp32:
    cmp al,'f'
    jne .other
    mov byte [kv_half],0
    mov qword [kv_bytes],MAX*16
.other:
    cmp al,'o'
    jne .size
    mov byte [is_qwen4],0
.size:
    cmp al,'c'
    jne .limit
    mov qword [prefill_limit],2
.limit:
    cmp al,'s'
    jne .large
    mov qword [ssm_bytes],-1
.large:
    cmp al,'l'
    jne .fail
    mov qword [ssm_bytes],LARGE
.fail:
    cmp al,'a'
    sete [fail_alloc]
    jmp serve_abi_loop

gpu_alloc:
    xor eax,eax
    cmp byte [fail_alloc],0
    jne .done
%ifdef SERVE_PREFIX
    test esi,esi
    jz alloc_vram
%endif
    cmp rdi,LARGE+(512 << 10)
    ja bad_shape
    mov eax,stage
.done:
    ret
gpu_dma_copy:
    cmp byte [no_snapshot],0
    je .copy
    cmp rdi,stage
    jb .copy
    cmp rdi,stage_end
    jb bad_shape
.copy:
    mov rcx,rdx
    rep movsb
    ret

encode_raw:
    cmp rdi,text_ids
    jne .encode
%ifdef SERVE_PREFIX
    ; The two endpoints share live KV. Poison only state they must restore.
    mov qword [forwarded],0
    mov qword [head_in],0
    push rdi
    mov edi,head
    mov ecx,HEAD
    mov al,0xcc
    rep stosb
    pop rdi
%endif
    mov qword [position],-1
    mov qword [ple_prev],-2
    push rdi
%ifdef SERVE_PREFIX
    mov edi,conv
    mov ecx,ssm-conv+64
%else
    mov edi,device_state
    mov ecx,ssm-device_state+64
%endif
    cmp qword [ssm_bytes],LARGE
    jne .poison
    add ecx,LARGE-64
.poison:
    mov al,0xcc
    rep stosb
    pop rdi
.encode:
    mov rcx,rdx
.next:
    movzx eax,byte [rsi]
    inc rsi
    stosd
    loop .next
    ret
clear_state:
    mov qword [position],0
    mov qword [ple_prev],-1
    ret

; Check every byte of a restored checkpoint before executing its suffix.
; First ID tags conv, final ID tags SSM and their xor tags PLE.
%macro REGION 3
    mov edi,%1
    mov ecx,%2
    mov al,%3
    test ebx,ebx
    jnz %%write
    repe scasb
    jne bad_shape
    jmp %%done
%%write:
    rep stosb
%%done:
%endmacro
pattern:
    mov r8,[position]
    test r8,r8
    jz .empty
    mov r9d,[text_ids]
    mov r10d,[text_ids+r8*4-4]
    mov r11d,-1
    cmp r8,1
    je .prev
    mov r11d,[text_ids+r8*4-8]
.prev:
    test ebx,ebx
    jnz .write_prev
    cmp [ple_prev],r11d
    jne bad_shape
    cmp [ple_prev+4],r10d
    jne bad_shape
    jmp .buffers
.write_prev:
    mov [ple_prev],r11d
    mov [ple_prev+4],r10d
.buffers:
%ifdef SERVE_PREFIX
    test ebx,ebx
    jz .recurrence
    mov qword [head_in],head
    REGION head,HEAD,r10b
.recurrence:
%endif
    REGION conv,24,r9b
    mov ecx,64
    cmp qword [ssm_bytes],LARGE
    jne .ssm
    mov ecx,LARGE
.ssm:
    REGION ssm,ecx,r10b
    xor r9b,r10b
    REGION hist,HIST,r9b
    xor edx,edx
    xor esi,esi
.row:
    mov r9d,[text_ids+rsi*4]
    mov r10d,8
    cmp byte [kv_half],1
    je .width
    mov r10d,16
.width:
    lea r11,[keys+rdx]
    REGION r11d,r10d,r9b
    not r9b
    lea r11,[values+rdx]
    REGION r11d,r10d,r9b
%ifdef Q4_QSA
    cmp qword [layers+IDX_KK],0
    je .skip_index
    mov edi,esi
    shl edi,8
    add edi,raw
    REGION edi,256,r9b
    mov eax,esi
    and eax,3
    cmp eax,3
    jne .skip_index
    mov edi,esi
    shr edi,2
    shl edi,8
    add edi,pooled
    not r9b
    REGION edi,256,r9b
.skip_index:
%endif
    add rdx,r10
    inc rsi
    cmp rsi,r8
    jb .row
%ifndef SERVE_PREFIX
    cmp byte [keys+rdx],0xcc
    jne bad_shape
    cmp byte [values+rdx],0xcc
    jne bad_shape
%endif
    ret
.empty:
    cmp qword [ple_prev],-1
    jne bad_shape
    ret

dump_state:
    push rsi
    push rdx
    mov eax,1
    mov edi,2
    mov esi,position
    mov edx,ssm+64-position
    syscall
    cmp rax,rdx
    jne bad_shape
    pop rdx
    pop rsi
    ret

prefill_ids:
    cmp byte [trace_state],1
    jne .forward
    inc byte [trace_state]
    call dump_state
.forward:
%ifdef SERVE_PREFIX
    add [forwarded],rdx
%endif
    mov rax,[position]
    lea rcx,[text_ids+rax*4]
    cmp rsi,rcx
    jne bad_shape
    test rdx,rdx
    jz bad_shape
    add rax,rdx
    cmp rax,[abi_prompt_toks]
    ja bad_shape
    push rax
    xor ebx,ebx
    call pattern
    pop qword [position]
    mov ebx,1
    jmp pattern
greedy_head:
%ifdef SERVE_PREFIX
project_head:
    mov eax,[abi_ready_pay+4]
    add rax,[forwarded]
    cmp rax,[abi_prompt_toks]
    jne bad_shape
    xor ebx,ebx
    call pattern
    cmp qword [head_in],head
    jne bad_shape
    mov eax,[ple_prev+4]
    REGION head,HEAD,al
%endif
    cmp byte [trace_state],0
    je .head
    call dump_state
.head:
    mov rax,[position]
    cmp rax,[abi_prompt_toks]
    jne bad_shape
sample_logits:
    mov eax,[ple_prev+4]
    ret
decode_token_piece:
    mov esi,abi_pending_tok
    mov edx,1
    ret
init_sampling:
%ifndef SERVE_PREFIX
project_head:
%endif
flush_graph:
    ret
decode_step_and_head:
    push rdi
    xor ebx,ebx
    call pattern
    mov rcx,[position]
    cmp rcx,[max_seq]
    jae bad_shape
    mov eax,[rsp]
    mov [text_ids+rcx*4],eax
    inc qword [position]
    mov ebx,1
    call pattern
    pop rax
    inc eax
    ret
bad_shape:
    mov edi,42
    jmp exit
success:
    xor edi,edi
exit:
    mov eax,60
    syscall

%include "serve_abi.inc"
%include "context_q4.inc"
