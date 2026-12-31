; One resident, immutable graph per process.
extern cc_create, cc_match, cc_put
%ifndef Q4_RECORD
%define Q4_RECORD 0x7ffff000        ; cc_create ceiling
%endif
%if Q4_RECORD < 85 || Q4_RECORD > 0x7ffff000
%error Q4_RECORD outside core bounds
%endif
%define Q4_HEADER 24                ; position, ple_prev[2], runtime profile
%define Q4_DESC_BYTES 24            ; device, fixed bytes, stride
%ifndef Q4_SLOTS
%define Q4_SLOTS 2
%endif
%if Q4_SLOTS < 1 || Q4_SLOTS > 1024
%error Q4_SLOTS outside core bounds
%endif
%ifdef Q4_OVERLAP
%ifndef Q4_DIRECT
%error Q4_OVERLAP requires Q4_DIRECT
%endif
%ifndef Q4_OVERLAP_MIN
%define Q4_OVERLAP_MIN 1
%elif Q4_OVERLAP_MIN < 1 || Q4_OVERLAP_MIN > 0x7fffffff
%error Q4_OVERLAP_MIN outside signed immediate bounds
%endif
%elifdef Q4_OVERLAP_MIN
%error Q4_OVERLAP_MIN requires Q4_OVERLAP
%endif
%ifdef Q4_REGIONS
%ifndef Q4_PAGED
%error Q4_REGIONS requires Q4_PAGED
%endif
%endif
%ifdef Q4_PAGED
%ifndef Q4_DISK
%error Q4_PAGED requires Q4_DISK
%endif
%ifdef SERVE_PREFIX
%if Q4_SLOTS != 2
%error The paged prefix controller reserves two RAM states
%endif
%ifdef ABI_PREFETCH
%error The paged prefix controller requires synchronous ABI requests
%endif
%endif
%endif

section .rodata
%ifdef Q4_DISK
extern cc_bind
%ifdef SERVE_PREFIX
%ifdef Q4_FIXTURE
q4_namespace: times 32 db 0x27
%else
q4_namespace: incbin "prefix.domain"
    times -(($-q4_namespace) != 32) db 0
%endif
%elifdef Q4_FIXTURE
q4_namespace: times 32 db 0xa5
%else
q4_namespace: incbin "context.domain"
    times -(($-q4_namespace) != 32) db 0
%endif
%elifdef SERVE_PREFIX
q4_namespace: db 'llm.asm/27dd4b6/qwen4/prefix/v1'
    times 32-($-q4_namespace) db 0
%else
q4_namespace: db 'llm.asm/db1c051/qwen4/v1'
    times 32-($-q4_namespace) db 0
%endif
%ifdef Q4_SAVE_STATUS
%ifndef Q4_DISK
%error Q4_SAVE_STATUS requires the disk or paged build
%endif
; Opt-in diagnostic for the single-owner ABI loop. Keep stdout framing intact.
extern cc_status
section .data
q4_event: db 'context.asm save req='
q4_event_req: times 16 db '0'
    db ' cut='
q4_event_cut: times 16 db '0'
    db ' admitted='
q4_admitted: db '0'
    db ' bound='
q4_bound: db '0'
    db ' errno='
q4_event_error: times 16 db '0'
    db 10
q4_event_len equ $-q4_event
q4_hex: db '0123456789abcdef'
section .text
; RAX -> 16 ASCII hexadecimal digits at RDI.
q4_format_hex:
    mov ecx,16
.next:
    rol rax,4
    mov edx,eax
    and edx,15
    mov dl,[q4_hex+rdx]
    mov [rdi],dl
    inc rdi
    dec ecx
    jnz .next
    ret

q4_save_event:
    sub rsp,8
    test eax,eax
    setnz byte [q4_admitted]
    add byte [q4_admitted],'0'
    ; An unsuccessful put may leave an earlier operation's status behind.
    xor eax,eax
    cmp byte [q4_admitted],'1'
    jne .format
    mov rdi,[q4_cache]
    call cc_status
    neg rax
.format:
    mov edi,q4_event_error
    call q4_format_hex
    mov rax,[abi_req_id]
    mov edi,q4_event_req
    call q4_format_hex
    mov rax,[q4_target]
    mov edi,q4_event_cut
    call q4_format_hex
    mov eax,1
    mov edi,2
    mov esi,q4_event
    mov edx,q4_event_len
    syscall
    add rsp,8
    ret
%endif
section .bss
q4_enabled: resb 1                   ; 0 cold, 1 combined, 2 host, 3 VRAM
%ifdef SERVE_PREFIX
q4_vram_ok: resb 1
%ifdef Q4_REGIONS
extern q4_read_costs, q4_choose
q4_priced: resb 1
q4_skip_save: resb 1
%endif
%endif
alignb 8
%ifdef Q4_OVERLAP
q4_put_result: resq 1
%ifdef Q4_AUDIT
q4_put_end: resq 1
q4_suffix_start: resq 1
q4_suffix_end: resq 1
q4_overlap_ns: resq 1
%endif
q4_tid: resd 1
alignb 16
    resb 1 << 20
q4_stack_top:
%endif
q4_cache: resq 1
q4_host: resq 1
q4_cached: resq 1
q4_target: resq 1
q4_capacity: resq 1
q4_payload: resq 1
%ifdef Q4_DIRECT
global q4_profile:hidden
%endif
q4_profile: resq 1
q4_fixed: resq 1
q4_stride: resq 1
q4_end: resq 1
%ifdef Q4_QSA
q4_regions: resq (4*64+1)*3
%else
q4_regions: resq (2*64+1)*3        ; GPU address, constant bytes, bytes/token
%endif

section .text
; Build the transfer plan from the same layer discriminator as graph_alloc.
; The loader has validated tensor dimensions and max_seq before allocation.
%macro Q4_REGION 3
    mov rax,%1
    test rax,rax
    jz .off
    mov [rdi],rax
    mov rax,%2
    mov [rdi+8],rax
    add [q4_fixed],rax
    jc .off
    mov rax,%3
    mov [rdi+16],rax
    add [q4_stride],rax
    jc .off
    add rdi,Q4_DESC_BYTES
%endmacro
q4_init:
    cmp byte [q4_enabled],0
    je .off
    cmp byte [is_qwen4],1
    jne .off
%ifdef SERVE_PREFIX
    ; A pooled row needs four raw rows. Host boundaries must not split a pool.
    cmp byte [q4_has_indexer],0
%ifdef Q4_QSA
    je .index_ok
    cmp byte [kv_half],1
    jne .off
    cmp qword [q4_idx_topk],2048
    jne .off
    cmp qword [hdim],256
    jne .off
    cmp qword [gqa_shift],3
    jne .off
    test qword [prefill_limit],3
    jnz .off
.index_ok:
%else
    jne .off
%endif
%endif
    cmp byte [mtp_disabled],1
    jne .off
    cmp byte [mtp_ready],0
    jne .off
    cmp qword [dim],2048
    jne .off
    cmp qword [hc_dim],8192
    jne .off
    mov rax,[nlayer]
    dec rax
    cmp rax,63
    ja .off
    cmp byte [kv_half],1
    ja .off
    mov rax,[max_seq]
    dec rax
    cmp rax,65535
    ja .off
    mov rax,[prefill_limit]
    test rax,rax
    jz .off
    cmp rax,[max_seq]
    ja .off
    shl rax,8
    mov al,[kv_half]
    shl rax,8
    mov al,[use_imma]
    shl rax,8
    cmp qword [ple_table_base],0
    setne al
%ifdef SERVE_PREFIX
    ; Bits 0..40 retain the original profile. Tag this layout independently.
    mov rdx,[max_seq]
    shl rdx,41
    or rax,rdx
    movzx edx,byte [kq_gemm_off]
    shl rdx,58
    or rax,rdx
    bts rax,63
%endif
    mov [q4_profile],rax
    mov r8,[kvwidth]
    test r8,r8
    jz .off
    cmp r8,0x7ffff000
    ja .off
    shl r8,2
    mov cl,[kv_half]
    shr r8,cl
    mov rax,r8
    imul rax,[max_seq]
    cmp rax,[kv_bytes]
    jne .off

    mov qword [q4_fixed],Q4_HEADER
    mov edi,q4_regions
    mov esi,state_ptrs
    mov ecx,layers
    mov rdx,[nlayer]
.layer:
    cmp qword [rcx+QKV],0
    je .attention
    Q4_REGION [rsi], [conv_bytes], 0
    Q4_REGION [rsi+8], [ssm_bytes], 0
    jmp .next
.attention:
    Q4_REGION [rsi], 0, r8
    Q4_REGION [rsi+8], 0, r8
.next:
    add rsi,16
    add rcx,320
    dec rdx
    jnz .layer
    Q4_REGION [s_ple_hist], 8192*9*4, 0
%ifdef Q4_QSA
    ; The pinned SM86 loader allocates FP16[128] per token and per
    ; completed four-token pool. Only trunk layers own reusable state.
    cmp byte [q4_has_indexer],0
    je .no_idx
    xor r9d,r9d
    xor r10d,r10d
    mov ecx,layers
.idx:
    cmp qword [rcx+IDX_KK],0
    je .next_idx
    cmp qword [rcx+QKV],0
    jne .off
    Q4_REGION [idx_raw_va+r9*8], 0, 256
    Q4_REGION [idx_pool_va+r9*8], 0, 64
    inc r10
.next_idx:
    add rcx,320
    inc r9
    cmp r9,[nlayer]
    jb .idx
    test r10,r10
    jz .off
    mov rax,[max_seq]
    shr rax,2
    cmp rax,[q4_idx_max_pools]
    ja .off
    mov rax,[max_seq]
    add rax,[q4_idx_max_pools]
    shl rax,8
    imul rax,r10
    cmp rax,[q4_idx_state_bytes]
    jne .off
    bts qword [q4_profile],59
.no_idx:
%endif
    mov [q4_end],rdi

    ; Limit checkpoints to whole chunks fitting header, u32 IDs and payload.
    mov eax,Q4_RECORD-80
    sub rax,[q4_fixed]
    jbe .off
    mov rcx,[q4_stride]
    add rcx,4
    xor edx,edx
    div rcx
    cmp rax,[max_seq]
    cmova rax,[max_seq]
    xor edx,edx
    div qword [prefill_limit]
    imul rax,[prefill_limit]
    test rax,rax
    jz .off
    mov [q4_capacity],rax
%ifdef SERVE_PREFIX
    ; Share all profile checks, but do not reserve host memory or bind
    ; the directory when measuring just the resident controller.
    cmp byte [q4_enabled],3
    jne .host
    mov byte [q4_vram_ok],1
    ret
.host:
%endif

    ; The core owns ordinary DRAM. Only this reusable staging area is
    ; CPU/GPU dual-mapped (NVRM SYSMEM | CPU | LOW_VA | CACHED).
    push rbp
    mov rbp,rsp
    and rsp,-16
    imul rax,[q4_stride]
    add rax,[q4_fixed]
    mov [q4_payload],rax
    mov rdi,rax
    mov esi,1|2|8|32
    call gpu_alloc
    test rax,rax
    jz .done
    mov [q4_host],rax
    mov edi,Q4_SLOTS
    mov rsi,[q4_capacity]
    lea rsi,[rsi*4+80]
    add rsi,[q4_payload]
%ifdef Q4_PAGED
    ; 8 keys on disk, room for two full states in RAM. Round to 64 KiB
    ; because tail pages occupy a full slot. Only the portable bytes
    ; depend on Q4 layout, so the same domain works for either format.
    extern cc_create_paged
    sub rsp,48
    mov qword [rsp],8
    mov [rsp+8],rsi
    mov qword [rsp+16],65536
    lea rax,[rsi+65535]
    and rax,-65536
    shl rax,1
    mov [rsp+24],rax
    shl rax,2
    mov [rsp+32],rax
    mov qword [rsp+40],0
    mov rdi,rsp
    mov esi,q4_namespace
    call cc_create_paged
    add rsp,48
%else
    mov edx,q4_namespace
    call cc_create
%endif
    mov [q4_cache],rax
%ifdef SERVE_PREFIX
    test rax,rax
    jz .done
    cmp byte [q4_enabled],1
    sete byte [q4_vram_ok]
%endif
%ifdef Q4_DISK
    test rax,rax
    jz .done
    ; Linux x86-64 fstat: only bind an open directory, never a model fd.
    sub rsp,144
    mov eax,5
    mov edi,3
    mov rsi,rsp
    syscall
    test rax,rax
    jnz .done
    mov eax,[rsp+24]
    and eax,0xf000
    cmp eax,0x4000
    jne .done
    mov rdi,[q4_cache]
    mov esi,3
    mov edx,8
    call cc_bind
%ifdef Q4_SAVE_STATUS
    test eax,eax
    setnz byte [q4_bound]
    add byte [q4_bound],'0'
%endif
%endif
.done:
    leave
.off:
    ret

%macro Q4_STAMP 1
%ifdef Q4_AUDIT
    push rdi
    mov edi,%1
    call q4_stamp
    pop rdi
%endif
%endmacro

%ifdef Q4_AUDIT
; FD 4: u32 request, u32 kind, i64 value. Kind 0 is a delivered ID or
; negative readback length. Kinds 1..4 are elapsed host ns for a call.
extern cc_borrow_exact
section .bss
q4_started: resq 1
%ifdef Q4_REGIONS
q4_dma_bytes: resq 1
%endif
section .text
q4_now:
    sub rsp,16
    mov eax,228                     ; clock_gettime(CLOCK_MONOTONIC)
    mov edi,1
    mov rsi,rsp
    syscall
    test rax,rax
    jnz .done
    imul rax,[rsp],1000000000
    add rax,[rsp+8]
.done:
    add rsp,16
    ret

q4_stamp:
    push rax
    push rsi
    push rdx
    push rcx
    push r11
    push rdi
    call q4_now
    test rax,rax
    js bad_shape
    pop rdi
    test edi,edi
    jz .start
    sub rax,[q4_started]
    call q4_event
    jmp .done
.start:
    mov [q4_started],rax
.done:
    pop r11
    pop rcx
    pop rdx
    pop rsi
    pop rax
    ret

q4_audit_word:
    push rax
    cdqe
    xor edi,edi
    call q4_event
    pop rax
    ret
q4_event:
    push rax
    push qword [abi_req_id]
    mov [rsp+4],edi
    mov eax,1
    mov edi,4
    mov rsi,rsp
    mov edx,16
    syscall
    cmp rax,16
    jne bad_shape
    add rsp,16
    ret

; The host transfer buffer is disjoint from the RAM slot. Poison the
; former, fetch every planned device region, compare to the slot, then
; return the host buffer to the normal suffix path.
q4_audit_restore:
    push r12
    mov r12,rax
    mov rdi,[q4_host]
    add rdi,Q4_HEADER
    lea rcx,[r12-Q4_HEADER]
    mov al,0xa5
    rep stosb
    xor edi,edi
    mov rsi,[q4_host]
    mov rsi,[rsi]
    call q4_transfer
    cmp rax,r12
    jne bad_shape
%ifdef Q4_REGIONS
    extern q4_region_source
    call q4_region_source
    mov rsi,rax
%else
    sub rsp,16
    mov rdi,[q4_cache]
    mov esi,text_ids
    mov rdx,[q4_host]
    mov rdx,[rdx]
    mov rcx,rsp
    call cc_borrow_exact
    mov rsi,[rsp]
    add rsp,16
    cmp rdx,r12
    jne bad_shape
%endif
    mov rdi,[q4_host]
    mov rcx,r12
    repe cmpsb
    jne bad_shape
    lea rax,[r12-Q4_HEADER]
    neg eax
    call q4_audit_word
    pop r12
    ret
%endif

; EDI=0 snapshot, EDI=1 restore. RSI=checkpoint position. Both directions
; share the validated plan. gpu_dma_copy waits for each copy semaphore.
q4_transfer:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov ebx,edi
%ifdef Q4_REGIONS
%ifdef Q4_AUDIT
    mov qword [q4_dma_bytes],0
%endif
%endif
    mov r12,rsi
    mov r13d,q4_regions
    mov r14,[q4_host]
    add r14,Q4_HEADER
    mfence
.next:
    mov r15,[r13+16]
    imul r15,r12
    add r15,[r13+8]
    mov rdi,r14
    mov rsi,[r13]
    mov rdx,r15
%ifdef Q4_PARTIAL
    ; Mode 2 only on a validated indexed extension. Leave holes at
    ; the *child* offsets. The page adapter supplies parent spans.
    cmp ebx,2
    jne .normal
    mov rax,[r13+16]
    imul rax,[q4_cached]
    add rsi,rax
    add rdi,rax
    sub rdx,rax
    jbe bad_shape
    jmp .copy
.normal:
%endif
    test ebx,ebx
    jz .copy
    xchg rsi,rdi
.copy:
%ifdef Q4_REGIONS
%ifdef Q4_AUDIT
    add [q4_dma_bytes],rdx
%endif
%endif
    call gpu_dma_copy
    add r14,r15
    add r13,Q4_DESC_BYTES
    cmp r13,[q4_end]
    jb .next
    mfence
%ifdef Q4_PARTIAL
    mov r10d,ebx                     ; propagate actual transfer mode to put
%endif
    mov rax,r14
    sub rax,[q4_host]
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

q4_checkpoint:
    dec rax
    xor edx,edx
    div qword [prefill_limit]
    imul rax,[prefill_limit]
    cmp rax,[q4_capacity]
    cmova rax,[q4_capacity]
    ret

%ifdef ABI_PREFETCH
extern cc_submit, cc_complete, cc_destroy
section .bss
q4_prefetch_ids: resd ABI_MAX_PROMPT
section .text
q4_prefetch:
    xor eax,eax
    cmp qword [q4_cache],0
    je .ret
    mov rdx,[abi_pay_len]
    test rdx,rdx
    jz .ret
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov edi,q4_prefetch_ids
    mov esi,abi_rx_buf
    call encode_raw
    sub rdi,q4_prefetch_ids
    shr rdi,2
    xor eax,eax
    cmp rdi,[max_seq]
    ja .done
    cmp rdi,[prefill_limit]
    jbe .done
    mov rax,rdi
    call q4_checkpoint
    mov rdx,rax
    mov rdi,[q4_cache]
    mov esi,q4_prefetch_ids
    call cc_submit
.done:
    leave
.ret:
    ret

q4_complete:
    xor eax,eax
    mov rdi,[q4_cache]
    test rdi,rdi
    jz .ret
    push rbp
    mov rbp,rsp
    and rsp,-16
    call cc_complete
    leave
.ret:
    ret

q4_shutdown:
    mov rdi,[q4_cache]
    test rdi,rdi
    jz .ret
    push rbp
    mov rbp,rsp
    and rsp,-16
    call cc_destroy
    leave
.ret:
    ret
%endif

; ABI_BEGIN has already encoded the entire prompt and checked max_seq.
; Entered from the engine's _start stack, align before calling SysV code.
q4_prefill:
    mov qword [q4_cached],0
%ifdef ABI_PREFETCH
    mov esi,1
    call q4_complete
%endif
    cmp qword [q4_cache],0
    je .cold
%ifdef SERVE_PREFIX
    cmp dword [temperature],0
%else
    cmp dword [abi_use_sample],0
%endif
    jne .cold
    mov rax,[abi_prompt_toks]
    cmp rax,[prefill_limit]
    jb .cold
    ; Leave at least one token for forward to regenerate head_in. Also
    ; save a single full chunk for a later extension of that prompt.
    je .target
    call q4_checkpoint
.target:
    mov [q4_target],rax
    push rbp
    mov rbp,rsp
    and rsp,-16
    mov rdi,[q4_cache]
    mov esi,text_ids
    mov rdx,[abi_prompt_toks]
    dec rdx
    cmp rdx,[q4_target]
    cmova rdx,[q4_target]
%ifdef Q4_REGIONS
    Q4_STAMP 0
    xor r9d,r9d
%ifdef SERVE_PREFIX
    cmp byte [q4_priced],0
    je .lookup
    mov rcx,[q4_target]
    mov r8,[q4_stride]
    imul r8,rcx
    add r8,[q4_fixed]
    mov r9,[prefill_limit]
    call q4_choose
    test rdx,rdx
    setz byte [q4_skip_save]
    test rax,rax
    jnz .chosen
    Q4_STAMP 1
    jmp .miss
.chosen:
    mov rdi,[q4_cache]
    mov esi,text_ids
    mov rdx,rax
    mov r9d,1
.lookup:
%endif
%endif
    mov rcx,[q4_host]
    mov r8,[q4_payload]
%ifdef Q4_REGIONS
    extern q4_region_match
    call q4_region_match
    Q4_STAMP 1
%else
    Q4_STAMP 0
    call cc_match
    Q4_STAMP 1
%endif
    test rax,rax
    jz .miss
    cmp rax,[q4_target]
    ja .miss
    cmp rax,[abi_prompt_toks]
    jae .miss
    mov rsi,rax
    imul rax,[q4_stride]
    add rax,[q4_fixed]
    cmp rax,rdx
    jne .miss
    mov rcx,[q4_host]
    cmp rsi,[rcx]
    jne .miss
    mov rax,[q4_profile]
    cmp rax,[rcx+16]
    jne .miss
    mov rax,rsi
    xor edx,edx
    div qword [prefill_limit]
    test rdx,rdx
    jnz .miss

    mov edi,1
    Q4_STAMP 0
    call q4_transfer
    Q4_STAMP 2
%ifdef Q4_AUDIT
    call q4_audit_restore
%endif
    mov rcx,[q4_host]
    mov rax,[rcx+8]
    mov [ple_prev],rax
    mov rax,[rcx]
    mov [position],rax
    mov [q4_cached],rax
    cmp rax,[q4_target]
    je .tail
    jmp .extend
.miss:
    call clear_state
.extend:
    mov rax,[position]
    lea rsi,[text_ids+rax*4]
    mov rdx,[q4_target]
    sub rdx,rax
    call prefill_ids
    mov rsi,[position]
    cmp rsi,[q4_target]
    jne bad_shape
%ifdef Q4_REGIONS
%ifdef SERVE_PREFIX
    cmp byte [q4_skip_save],0
    jne .tail
%endif
%endif
    mov rcx,[q4_host]
    mov [rcx],rsi
    mov rax,[ple_prev]
    mov [rcx+8],rax
    mov rax,[q4_profile]
    mov [rcx+16],rax
    xor edi,edi
%ifdef Q4_PARTIAL
    cmp qword [q4_cached],0
    je .capture
    bt qword [q4_profile],59
    jnc .capture
    mov edi,2
.capture:
%endif
    Q4_STAMP 0
    call q4_transfer
    Q4_STAMP 3
    mov r8,rax
%ifdef Q4_REGIONS
%ifdef Q4_AUDIT
    mov rax,[q4_dma_bytes]          ; kind 6: bytes submitted, excluding header
    mov edi,6
    call q4_event
%endif
%endif
%ifdef Q4_OVERLAP
    ; clone inherits R8 (bytes) and R9 (capture mode). No CLONE_SETTLS.
    mov r9d,r10d
    mov rax,[abi_prompt_toks]
    sub rax,[q4_target]
    cmp rax,Q4_OVERLAP_MIN
    jl .serial
    mov eax,56                       ; clone: VM | FS | FILES | SIGHAND | THREAD
    mov edi,0x10f00 | 0x100000 | 0x200000 ; PARENT_SETTID | CHILD_CLEARTID
    mov esi,q4_stack_top
    mov edx,q4_tid
    mov r10d,q4_tid
    syscall
    test rax,rax
    js .serial
    jz .worker

%ifdef Q4_AUDIT
    call q4_now
    mov [q4_suffix_start],rax
%endif
    mov rax,[q4_target]
    lea rsi,[text_ids+rax*4]
    mov rdx,[abi_prompt_toks]
    sub rdx,rax
    call prefill_ids
%ifdef Q4_AUDIT
    call q4_now
    mov [q4_suffix_end],rax
%endif
.join:
    ; Linux clears the TID and wakes a shared futex at thread exit.
    mov edx,[q4_tid]
    test edx,edx
    jz .joined
    mov eax,202                      ; futex(FUTEX_WAIT, tid, NULL)
    mov edi,q4_tid
    xor esi,esi
    xor r10d,r10d
    syscall
    jmp .join
.joined:
%ifdef Q4_AUDIT
    mov rax,[q4_suffix_end]
    mov rdx,[q4_suffix_start]
    test rax,rax
    js bad_shape
    test rdx,rdx
    js bad_shape
    cmp rax,[q4_put_end]
    cmova rax,[q4_put_end]
    cmp rdx,[q4_started]
    cmovb rdx,[q4_started]
    xor ecx,ecx
    sub rax,rdx
    cmovb rax,rcx
    mov [q4_overlap_ns],rax
%endif
    jmp .report
.worker:
    call .put
    mov eax,60                       ; exit this thread only
    xor edi,edi
    syscall
    ud2
.serial:
    call .put
%ifdef Q4_AUDIT
    mov qword [q4_overlap_ns],-1
%endif
    jmp .report
.put:
    sub rsp,8
%ifdef Q4_AUDIT
    call q4_now
    mov [q4_started],rax
%endif
    mov r10d,r9d
%endif
%ifdef Q4_REGIONS
    mov rax,[q4_end]
    sub rax,q4_regions
    xor edx,edx
    mov ecx,Q4_DESC_BYTES
    div rcx
%endif
    mov rcx,[q4_host]
    mov rdx,[q4_target]              ; position advances during suffix prefill
    mov esi,text_ids
    mov rdi,[q4_cache]
%ifdef Q4_REGIONS
%ifdef Q4_PARTIAL
    extern q4_partial_put
%endif
    extern q4_region_put
    mov r9,[q4_cached]
    push rax
    push q4_regions
%ifndef Q4_OVERLAP
    Q4_STAMP 0
%endif
%ifdef Q4_PARTIAL
    cmp r10d,2
    jne .complete
    call q4_partial_put
    jmp .submitted
.complete:
%endif
    call q4_region_put
.submitted:
%ifdef Q4_OVERLAP
    mov [q4_put_result],rax
%ifdef Q4_AUDIT
    call q4_now
    mov [q4_put_end],rax
%endif
    add rsp,24
    ret
.report:
%ifdef Q4_AUDIT
    mov rax,[q4_put_end]
    test rax,rax
    js bad_shape
    cmp qword [q4_started],0
    jl bad_shape
    sub rax,[q4_started]
    mov edi,4
    call q4_event
%endif
    mov rax,[q4_put_result]
%else
    Q4_STAMP 4
    add rsp,16
%endif
%else
    Q4_STAMP 0
    call cc_put                     ; a failed save still leaves a valid graph
    Q4_STAMP 4
%endif
%ifdef Q4_AUDIT
%ifdef Q4_PAGED
    ; Kind 5: 0 rejected, 1 whole, 2 appended. No cache operation here.
    mov edi,5
    call q4_event
%ifdef Q4_OVERLAP
    ; Kind 7: -1 synchronous, otherwise worker/suffix intersection in ns.
    mov rax,[q4_overlap_ns]
    mov edi,7
    call q4_event
%endif
%endif
%endif
%ifdef Q4_SAVE_STATUS
    call q4_save_event
%endif
.tail:
    leave
    mov rax,[position]
    mov rdx,[abi_prompt_toks]
    sub rdx,rax
    jz .done
    lea rsi,[text_ids+rax*4]
    jmp prefill_ids
.done:
    ret
.cold:
    call clear_state
    mov esi,text_ids
    mov rdx,[abi_prompt_toks]
    jmp prefill_ids
