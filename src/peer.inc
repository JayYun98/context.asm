; One request per connected blocking stream, trusted peers only.
; Both endpoints own their own arena. The caller owns the stream and timeout.
global cc_fetch, cc_serve
%define QUERY 'CTXGET01'
%define QSIZE 48

send_all:
    mov r10d,0x4000               ; MSG_NOSIGNAL
    xor r8d,r8d
    xor r9d,r9d
.next:
    mov eax,44
    syscall
    cmp rax,-4
    je .next
    test rax,rax
    jle .fail
    add rsi,rax
    sub rdx,rax
    jnz .next
    xor eax,eax
    ret
.fail:
    mov rax,-1
    ret

; cc_serve(cache, fd) -> 1 served, 0 miss, -1 malformed/transport failure
cc_serve:
    enter_fn
    mov r12,rdi
    mov r13,rsi
    mov r14,[r12+Cache.scratch]
    add r14,[r12+Cache.limit]
    mov rdi,r13
    mov rsi,r14
    mov edx,QSIZE
    call read_all
    test rax,rax
    js .fail
    mov rax,QUERY
    cmp [r14],rax
    jne .fail
    mov r15,[r14+8]
    lea rax,[r15-1]
    cmp rax,MAX_IDS-1
    ja .fail
    mov rdi,r13
    lea rsi,[r14+QSIZE]
    lea rdx,[r15*4]
    call read_all
    test rax,rax
    js .fail
    lea rdi,[r12+Cache.domain]
    lea rsi,[r14+16]
    mov ecx,4
    repe cmpsq
    jne .miss
    mov rdi,r12
    lea rsi,[r14+QSIZE]
    mov rdx,r15
    mov ecx,1                    ; portable record, including digest
    xor r8d,r8d
    call resolve
    test rax,rax
    jz .miss
    inc qword [r12+Cache.clock]
    mov rcx,[r12+Cache.clock]
    mov [rax-8],rcx
    mov rsi,rax
    mov rdx,[rax+Record.size]
    mov ebx,1
    jmp .send
.miss:
    mov qword [r14],0
    mov rsi,r14
    mov edx,8
    xor ebx,ebx
.send:
    mov rdi,r13
    call send_all
    test rax,rax
    js .fail
    mov rax,rbx
    jmp .done
.fail:
    mov rax,-1
.done:
    leave_fn

; cc_fetch(cache, fd, ids, count) -> admitted prefix length, 0 miss, -1 error
cc_fetch:
    enter_fn
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    lea rax,[rcx-1]
    cmp rax,MAX_IDS-1
    ja .fail
    mov rbx,[r12+Cache.scratch]
    mov rax,QUERY
    mov [rbx],rax
    mov [rbx+8],r15
    lea rdi,[rbx+16]
    lea rsi,[r12+Cache.domain]
    mov ecx,4
    rep movsq
    mov rdi,r13
    mov rsi,rbx
    mov edx,QSIZE
    call send_all
    test rax,rax
    js .fail
    mov rdi,r13
    mov rsi,r14
    lea rdx,[r15*4]
    call send_all
    test rax,rax
    js .fail
    mov rdi,r13
    mov rsi,rbx
    mov edx,8
    call read_all
    test rax,rax
    js .fail
    cmp qword [rbx],0
    je .done
    lea rsi,[rbx+8]
    mov edx,Record_size-8
    call read_all
    test rax,rax
    js .fail
    mov rdi,r12
    mov rsi,rbx
    call check_header
    test rax,rax
    jz .fail
    mov rcx,[rbx+Record.count]
    cmp rcx,r15
    ja .fail
    mov rdi,r13
    lea rsi,[rbx+Record_size]
    lea rdx,[rax-Record_size]
    call read_all
    test rax,rax
    js .fail
    mov rcx,[rbx+Record.count]
    lea rdi,[rbx+Record_size]
    mov rsi,r14
    repe cmpsd
    jne .fail
    mov rdi,r12
    mov rsi,rbx
    mov rdx,[rbx+Record.size]
    call cc_import
    test rax,rax
    jz .fail
    mov rax,[rbx+Record.count]
    jmp .done
.fail:
    mov rax,-1
.done:
    leave_fn
