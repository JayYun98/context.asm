global cc_submit, cc_complete

cc_submit:
    paged_dispatch submit
    xor eax,eax
    cmp qword [rdi+Cache.worker],0
    jne .ret
    cmp qword [rdi+Cache.files],0
    je .ret
    test rsi,rsi
    jz .ret
    lea rcx,[rdx-1]
    cmp rcx,MAX_IDS-1
    ja .ret
    enter_fn
    mov r12,rdi
    mov r13,[r12+Cache.scratch]
    add r13,[r12+Cache.limit]
    mov r14,rdx
    mov rdi,r13
    mov rcx,rdx
    rep movsd
    mov rdi,r12
    mov rsi,r13
    call find_ram
    mov r15,r11
    cmp r15,r14
    jae .skip

    xor edi,edi
    mov rsi,[r12+Cache.limit]
    mov edx,3
    mov r10d,0x21                 ; MAP_SHARED | MAP_ANONYMOUS
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    test rax,rax
    js .skip
    mov rbx,rax
    mov eax,57                    ; fork: only the result buffer is shared
    syscall
    test rax,rax
    jz .worker
    js .unmap
    mov [r12+Cache.worker],rax
    mov [r12+Cache.incoming],rbx
    mov qword [r12+Cache.stale],0
    mov eax,1
    leave_fn
.unmap:
    mov rdi,rbx
    mov rsi,[r12+Cache.limit]
    mov eax,11
    syscall
.skip:
    xor eax,eax
    leave_fn
.ret:
    ret

.worker:
    mov [r12+Cache.scratch],rbx
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    mov rcx,r15
    call disk_candidate
    test rax,rax
    js .miss
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    mov rcx,rax
    call read_verified
    test eax,eax
    jz .miss
    xor edi,edi
    jmp .exit
.miss:
    mov edi,1
.exit:
    mov eax,60
    syscall
    ud2

discard_worker:
    cmp qword [rdi+Cache.worker],0
    je .done
    push rdi
    push rsi
    push rdx
    sub rsp,8
    mov qword [rdi+Cache.stale],1
    mov esi,1
    call cc_complete
    add rsp,8
    pop rdx
    pop rsi
    pop rdi
.done:
    ret

cc_complete:
    paged_dispatch complete
    xor eax,eax
    cmp qword [rdi+Cache.worker],0
    je .ret
    enter_fn
    sub rsp,16
    mov r12,rdi
    mov r13,[r12+Cache.incoming]
    xor edx,edx
    test rsi,rsi
    setz dl                       ; WNOHANG
    mov rdi,[r12+Cache.worker]
    mov rsi,rsp
    xor r10d,r10d
.wait:
    mov eax,61                    ; wait4 for this PID only
    syscall
    cmp rax,-4
    je .wait
    mov rbx,-11
    test rax,rax
    jz .done
    mov ebx,0
    js .release
    cmp dword [rsp],0
    jne .release
    cmp qword [r12+Cache.stale],0
    jne .release
    mov rdi,r12
    mov rsi,r13
    call install
    mov rbx,[r13+Record.count]
.release:
    mov qword [r12+Cache.worker],0
    mov qword [r12+Cache.incoming],0
    mov rdi,r13
    mov rsi,[r12+Cache.limit]
    mov eax,11
    syscall
.done:
    mov rax,rbx
    add rsp,16
    leave_fn
.ret:
    ret
