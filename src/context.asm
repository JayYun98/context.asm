bits 64
default rel
%include "limits.inc"
section .note.GNU-stack noalloc noexec nowrite progbits
section .text

; One owner. All public routines use the SysV AMD64 ABI.
struc Cache
    .size:      resq 1
    .slots:     resq 1
    .limit:     resq 1
    .stride:    resq 1
    .clock:     resq 1
    .scratch:   resq 1
    .domain:    resb 32
    .dir:       resq 1
    .files:     resq 1
    .status:    resq 1
    .tier:      resq 1
    .worker:    resq 1
    .incoming:  resq 1
    .stale:     resq 1
    .temp:      resb 48
    .path:      resb 32
    .pager:     resq 1
endstruc

struc Record
    .magic:     resq 1
    .size:      resq 1
    .count:     resq 1
    .bytes:     resq 1
    .domain:    resb 32
    .digest:    resq 1
    .reserved:  resq 1
endstruc
%define MAGIC 'CTXASM01'
%define MAX_IDS 1048576
%define FIRST Cache_size+8

; Private optional store. The freestanding backend lives in the paged
; build only. No references to external symbols in the NASM core.
struc Backend
    .ops:       resq 1
    .scratch:   resq 1
    .status:    resq 1
    .tier:      resq 1
endstruc
struc Methods
    .close:     resq 1
    .save:      resq 1
    .lookup:    resq 1
    .bind:      resq 1
    .flush:     resq 1
    .submit:    resq 1
    .complete:  resq 1
    .prefetch:  resq 1
    .put:       resq 1
    .match:     resq 1
endstruc

%macro paged_dispatch 1
    mov rax,[rdi+Cache.pager]
    test rax,rax
    jz %%ordinary
    mov r11,[rax+Backend.ops]
    cmp qword [r11+Methods.%1],0
    je %%ordinary
    mov rdi,rax
    jmp [r11+Methods.%1]
%%ordinary:
%endmacro

%macro enter_fn 0
    push rbx
    push r12
    push r13
    push r14
    push r15
%endmacro
%macro leave_fn 0
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
%endmacro

global cc_create, cc_destroy, cc_put, cc_match, cc_export, cc_import
global cc_status, cc_tier
global cc_abi_version, cc_record_version, cc_capture, cc_borrow, cc_borrow_exact
cc_abi_version:
    mov eax,1
    ret
cc_record_version:
    mov eax,1
    ret

global cc_backend_attach:hidden, cc_backend_get:hidden, cc_backend_digest:hidden
cc_backend_attach:
    mov [rdi+Cache.pager],rsi
    mov rax,[rdi+Cache.scratch]
    mov [rsi+Backend.scratch],rax
    lea rax,[rdi+Cache.status]
    mov [rsi+Backend.status],rax
    lea rax,[rdi+Cache.tier]
    mov [rsi+Backend.tier],rax
    ret
cc_backend_get:
    mov rax,[rdi+Cache.pager]
    ret
cc_backend_digest:
    jmp digest

cc_create:
    lea rax,[rdi-1]
    cmp rax,1023
    ja .fail
    cmp rsi,Record_size+5
    jb .fail
    cmp rsi,CC_RECORD_MAX
    ja .fail
    test rdx,rdx
    jz .fail
    enter_fn
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    lea r15,[rsi+15]
    and r15,-8
    lea rsi,[rdi+1]
    imul rsi,r15
    add rsi,FIRST+48+MAX_IDS*4
    xor edi,edi
    mov edx,3
    mov r10d,0x22
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    test rax,rax
    js .error
    mov [rax+Cache.size],rsi
    mov [rax+Cache.slots],r12
    mov [rax+Cache.limit],r13
    mov [rax+Cache.stride],r15
    mov qword [rax+Cache.dir],-1
    imul r15,r12
    lea rdx,[rax+r15+FIRST]
    mov [rax+Cache.scratch],rdx
    lea rdi,[rax+Cache.domain]
    mov rsi,r14
    mov ecx,4
    rep movsq
    jmp .done
.error:
    xor eax,eax
.done:
    leave_fn
.fail:
    xor eax,eax
    ret

cc_destroy:
    mov rax,[rdi+Cache.pager]
    test rax,rax
    jz .ordinary
    push rdi
    mov rdi,rax
    mov rax,[rdi+Backend.ops]
    call [rax+Methods.close]
    pop rdi
    jmp .release
.ordinary:
    call discard_worker
.release:
    mov rsi,[rdi+Cache.size]
    mov eax,11
    syscall
    ret

cc_status:
    mov rax,[rdi+Cache.status]
    ret
cc_tier:
    mov rax,[rdi+Cache.tier]
    ret

; Find a complete checkpoint only. Partial matches cannot restore recurrence.
find_ram:
    mov r8,rsi
    lea r9,[rdi+FIRST]
    mov r10,rdi
    xor r11d,r11d
    xor eax,eax
.scan:
    mov rcx,[r9+Record.count]
    cmp rcx,rdx
    ja .next
    cmp rcx,r11
    jbe .next
    lea rdi,[r9+Record_size]
    mov rsi,r8
    repe cmpsd
    jne .next
    mov rax,r9
    mov r11,[r9+Record.count]
.next:
    add r9,[r10+Cache.stride]
    cmp r9,[r10+Cache.scratch]
    jb .scan
    ret

; Copy an already validated, external or scratch record into the pool.
install:
    enter_fn
    mov r12,rdi
    mov r13,rsi
    lea rsi,[r13+Record_size]
    mov rdx,[r13+Record.count]
    call select_slot
    mov rdi,rax
    mov rsi,r13
    mov rcx,[rsi+Record.size]
    rep movsb
    call publish_slot
    leave_fn

; r12=ordinary cache, rsi=IDs, rdx=count. Return the replacement address
; without touching the existing record. find_ram preserves rdx.
select_slot:
    sub rsp,8
    mov rdi,r12
    call find_ram
    add rsp,8
    test rax,rax
    jz .victim
    cmp [rax+Record.count],rdx
    je .done
.victim:
    lea rax,[r12+FIRST]
    mov rdi,rax
.loop:
    mov rcx,[rdi-8]
    cmp rcx,[rax-8]
    cmovb rax,rdi
    add rdi,[r12+Cache.stride]
    cmp rdi,[r12+Cache.scratch]
    jb .loop
.done:
    ret

; r12=ordinary cache, rax=complete sealed record in a RAM slot.
publish_slot:
    mov qword [r12+Cache.stale],1
    inc qword [r12+Cache.clock]
    mov rdx,[r12+Cache.clock]
    mov [rax-8],rdx
    ret

cc_capture:
    test r9,r9
    jz save_record.fail
    jmp save_record
cc_put:
    xor r9d,r9d
save_record:
    lea rax,[rdx-1]
    cmp rax,MAX_IDS-1
    ja .fail
    test r8,r8
    jz .fail
    cmp r8,[rdi+Cache.limit]
    ja .fail
    lea rax,[r8+rdx*4+Record_size]
    cmp rax,[rdi+Cache.limit]
    ja .fail
    enter_fn
    mov r12,rdi
    mov r13,[r12+Cache.scratch]
    mov r14,r9
    ; Only callbacks need a full staging record on the page path. For a
    ; plain put all input sizes have now been checked; pass the slices on.
    test r14,r14
    jnz .prepare
    mov r10,[r12+Cache.pager]
    test r10,r10
    jz .ordinary_put
    mov rdi,r10
    mov rax,[rdi+Backend.ops]
    call [rax+Methods.put]
    leave_fn
.ordinary_put:
    ; Stage when the payload or IDs alias the arena we are about to edit.
    mov r10,rsi
    sub r10,r12
    cmp r10,[r12+Cache.size]
    jb .prepare
    mov r10,rcx
    sub r10,r12
    cmp r10,[r12+Cache.size]
    jb .prepare
    push rax
    push rsi
    push rcx
    push r8
    call select_slot
    mov r13,rax
    pop r8
    pop rcx
    pop rsi
    pop rax
.prepare:
    mov r9,MAGIC
    mov [r13+Record.magic],r9
    mov [r13+Record.size],rax
    mov [r13+Record.count],rdx
    mov [r13+Record.bytes],r8
    mov qword [r13+Record.reserved],0
    mov r10,rsi
    mov r11,rcx
    lea rdi,[r13+Record.domain]
    lea rsi,[r12+Cache.domain]
    mov ecx,4
    rep movsq
    lea rdi,[r13+Record_size]
    mov rsi,r10
    mov rcx,rdx
    rep movsd
    test r14,r14
    jz .copy
    ; SysV: enter_fn aligned rsp; r12/r13 survive the engine call.
    mov rsi,rdi
    mov rdi,r11
    mov rdx,r8
    call r14
    cmp rax,[r13+Record.bytes]
    jne .cancel
    jmp .publish
.copy:
    ; On a direct put with a word-aligned payload, seal the external
    ; bytes while copying them. Do not rescan a large, just-written slot.
    cmp r13,[r12+Cache.scratch]
    je .plain
    cmp r8,4096
    jb .plain
    test byte [r13+Record.count],1
    jnz .plain
    mov r10,rdi
    mov rdi,r13
    call digest_copy
    jmp .sealed
.plain:
    mov rsi,r11
    mov rcx,r8
    rep movsb
.publish:
    mov rdi,[r12+Cache.pager]
    test rdi,rdi
    jz .ordinary
    mov rsi,r13
    mov edx,1
    mov rax,[rdi+Backend.ops]
    call [rax+Methods.save]
    leave_fn
.ordinary:
    mov rdi,r13
    call digest
.sealed:
    mov [r13+Record.digest],rax
    cmp r13,[r12+Cache.scratch]
    je .staged
    mov rax,r13
    call publish_slot
    jmp .admitted
.staged:
    mov rdi,r12
    mov rsi,r13
    call install
.admitted:
    mov qword [r12+Cache.status],0
    cmp qword [r12+Cache.files],0
    je .done
    mov rdi,r12
    mov rsi,r13
    call persist
    mov [r12+Cache.status],rax
.done:
    mov eax,1
    leave_fn
.cancel:
    xor eax,eax
    leave_fn
.fail:
    xor eax,eax
    ret

cc_borrow_exact:
    mov qword [rcx],0
    mov r9d,3
    jmp lookup
cc_borrow:
    mov qword [rcx],0
    mov r9d,2
    jmp lookup
cc_match:
    paged_dispatch match
    xor r9d,r9d
    jmp lookup
cc_export:
    mov r9d,1
lookup:
    mov qword [rdi+Cache.tier],0
    enter_fn
    mov r12,rdi
    mov r13,rcx
    mov r14,r8
    mov r15,r9
    mov r8,rcx                     ; borrowed view override for contiguous page runs
    mov ecx,r9d
    call resolve
    test rax,rax
    jz .miss
    mov rbx,rax
    mov rdx,[rbx+Record.bytes]
    mov rax,[rbx+Record.count]
    lea rsi,[rbx+rax*4+Record_size]
    cmp r15,2
    jae .borrow
    test r15,r15
    jz .copy
    mov rdx,[rbx+Record.size]
    mov rsi,rbx
.copy:
    cmp rdx,r14
    ja .miss
    mov rdi,r13
    mov rcx,rdx
    rep movsb
    jmp .touch
.borrow:
    cmp qword [r13],0
    jne .touch
    mov [r13],rsi
.touch:
    inc qword [r12+Cache.clock]
    mov rcx,[r12+Cache.clock]
    mov [rbx-8],rcx
    leave_fn
.miss:
    mov qword [r12+Cache.tier],0
    xor eax,eax
    xor edx,edx
    leave_fn

%include "record.inc"
%include "storage.inc"
%include "async.inc"
%include "peer.inc"
