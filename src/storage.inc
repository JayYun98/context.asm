global cc_bind, cc_prefetch, cc_schedule

; The caller owns a dedicated directory fd until detach. One writer per dir.
cc_bind:
    paged_dispatch bind
    cmp rdx,1024
    ja .bad
    test rdx,rdx
    jz .set
    cmp rsi,0x7fffffff
    ja .bad
.set:
    call discard_worker
    mov [rdi+Cache.dir],rsi
    mov [rdi+Cache.files],rdx
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret

; rdi fd, rsi buffer, rdx bytes. Return 0 or negative errno.
read_all:
    xor r8d,r8d
    jmp transfer
write_all:
    mov r8d,1
transfer:
    mov eax,r8d
    syscall
    cmp rax,-4
    je transfer
    test rax,rax
    js .ret
    jz .short
    add rsi,rax
    sub rdx,rax
    jnz transfer
    xor eax,eax
.ret:
    ret
.short:
    mov rax,-5
    ret

; ecx=index, rdi=destination.
filename:
    mov dword [rdi],'ctx-'
    mov edx,8
.loop:
    mov eax,ecx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .digit
    add al,39
.digit:
    mov [rdi+rdx+3],al
    shr ecx,4
    dec edx
    jnz .loop
    mov byte [rdi+12],0
    ret

; Probe occupied slots to avoid evicting a different key while space is
; available. The original hash slot is the victim only when all are full.
choose_slot:
    enter_fn
    sub rsp,256
    mov r12,rdi
    mov r13,rsi
    mov rcx,[r13+Record.count]
    xor eax,eax
.hash:
    imul rax,rax,16777619
    mov edx,[r13+rcx*4+Record_size-4]
    xor rax,rdx
    loop .hash
    xor edx,edx
    div qword [r12+Cache.files]
    mov r14,rdx
    mov r15,[r12+Cache.files]
.probe:
    mov ecx,r14d
    lea rdi,[r12+Cache.path]
    call filename
    test r15,r15
    jz .done
    mov rdi,[r12+Cache.dir]
    lea rsi,[r12+Cache.path]
    mov edx,0xa0800
    mov eax,257
    syscall
    test rax,rax
    js .done
    mov rbx,rax
    mov rdi,rax
    mov rsi,rsp
    mov edx,Record_size
    call read_all
    test rax,rax
    js .use
    mov rdi,r12
    mov rsi,rsp
    call check_header
    test rax,rax
    jz .use
    mov rax,[r13+Record.count]
    cmp [rsp+Record.count],rax
    jne .next
    shl rax,2
    mov [rsp+240],rax
    lea rax,[r13+Record_size]
    mov [rsp+248],rax
.ids:
    mov edx,232
    cmp rdx,[rsp+240]
    cmova rdx,[rsp+240]
    mov [rsp+232],rdx
    mov rdi,rbx
    mov rsi,rsp
    call read_all
    test rax,rax
    js .use
    mov rdi,rsp
    mov rsi,[rsp+248]
    mov rcx,[rsp+232]
    repe cmpsb
    jne .next
    mov [rsp+248],rsi
    mov rcx,[rsp+232]
    sub [rsp+240],rcx
    jnz .ids
.use:
    mov rdi,rbx
    mov eax,3
    syscall
.done:
    add rsp,256
    leave_fn
.next:
    mov rdi,rbx
    mov eax,3
    syscall
    inc r14
    xor ecx,ecx
    cmp r14,[r12+Cache.files]
    cmovae r14,rcx
    dec r15
    jmp .probe

persist:
    enter_fn
    mov r12,rdi
    mov r13,rsi
    call choose_slot
    lea rdi,[r12+Cache.temp]
    mov esi,4
    xor edx,edx
    mov eax,318
    syscall
    cmp rax,4
    jne .io
    lea rdi,[r12+Cache.temp]
    mov ecx,[rdi]
    call filename
    mov byte [rdi],'.'
    mov rsi,rdi
    mov rdi,[r12+Cache.dir]
    mov edx,0xa00c1               ; WRONLY | CREAT | EXCL | NOFOLLOW | CLOEXEC
    mov r10d,0o600
    mov eax,257
    syscall
    test rax,rax
    js .done
    mov r14,rax
    mov rdi,rax
    mov rsi,r13
    mov rdx,[r13+Record.size]
    call write_all
    test rax,rax
    js .close
    mov rdi,r14
    mov eax,74
    syscall
.close:
    mov r15,rax
    mov rdi,r14
    mov eax,3
    syscall
    test r15,r15
    cmovs rax,r15
    test rax,rax
    js .cleanup
    mov rdi,[r12+Cache.dir]
    lea rsi,[r12+Cache.temp]
    mov rdx,rdi
    lea r10,[r12+Cache.path]
    mov eax,264
    syscall
    test rax,rax
    js .cleanup
    mov eax,74
    syscall
    jmp .done
.cleanup:
    mov r15,rax
    mov rdi,[r12+Cache.dir]
    lea rsi,[r12+Cache.temp]
    xor edx,edx
    mov eax,263
    syscall
    mov rax,r15
    jmp .done
.io:
    mov rax,-5
.done:
    leave_fn

; Look at headers and tokens only. Keep the best candidate's fd open
; across rename. Inputs cache, ids, count, minimum length (exclusive).
; Returns fd or -1. Scratch is private to this owner.
disk_candidate:
    enter_fn
    sub rsp,32
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    mov qword [rsp],-1
    mov qword [rsp+8],0
    mov rbx,[r12+Cache.scratch]
.scan:
    mov rcx,[rsp+8]
    cmp rcx,[r12+Cache.files]
    jae .done
    inc qword [rsp+8]
    lea rdi,[r12+Cache.path]
    call filename
    mov rdi,[r12+Cache.dir]
    lea rsi,[r12+Cache.path]
    mov edx,0xa0800               ; RDONLY | NOFOLLOW | CLOEXEC | NONBLOCK
    mov eax,257
    syscall
    test rax,rax
    js .scan
    mov [rsp+16],rax
    mov rdi,rax
    mov rsi,rbx
    mov edx,Record_size
    call read_all
    test rax,rax
    js .reject
    mov rdi,r12
    mov rsi,rbx
    call check_header
    test rax,rax
    jz .reject
    mov rdx,[rbx+Record.count]
    cmp rdx,r14
    ja .reject
    cmp rdx,r15
    jbe .reject
    shl rdx,2
    mov rdi,[rsp+16]
    lea rsi,[rbx+Record_size]
    call read_all
    test rax,rax
    js .reject
    mov rcx,[rbx+Record.count]
    mov rsi,r13
    lea rdi,[rbx+Record_size]
    repe cmpsd
    jne .reject
    mov r15,[rbx+Record.count]
    mov rax,[rsp+16]
    xchg rax,[rsp]
    test rax,rax
    js .scan
    jmp .close
.reject:
    mov rax,[rsp+16]
.close:
    mov rdi,rax
    mov eax,3
    syscall
    jmp .scan
.done:
    mov rax,[rsp]
    add rsp,32
    leave_fn

; Load the selected file again from byte zero. No admission until all
; bytes, exact EOF, token prefix and digest have been verified.
read_verified:
    enter_fn
    sub rsp,16
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    mov rbx,[r12+Cache.scratch]
    mov rdi,r15
    xor esi,esi
    xor edx,edx
    mov eax,8
    syscall
    test rax,rax
    jnz .bad
    mov rsi,rbx
    mov edx,Record_size
    call read_all
    test rax,rax
    js .bad
    mov rdi,r12
    mov rsi,rbx
    call check_header
    test rax,rax
    jz .bad
    mov rdi,r15
    lea rsi,[rbx+Record_size]
    lea rdx,[rax-Record_size]
    call read_all
    test rax,rax
    js .bad
    mov rsi,rsp
    mov edx,1
    xor eax,eax
    syscall
    test rax,rax
    jnz .bad
    mov rcx,[rbx+Record.count]
    cmp rcx,r14
    ja .bad
    mov rsi,r13
    lea rdi,[rbx+Record_size]
    repe cmpsd
    jne .bad
    mov rdi,rbx
    call digest
    cmp [rbx+Record.digest],rax
    jne .bad
    mov eax,1
    jmp .close
.bad:
    xor eax,eax
.close:
    mov rbx,rax
    mov rdi,r15
    mov eax,3
    syscall
    mov rax,rbx
    add rsp,16
    leave_fn

; Resolve the best complete prefix across both tiers.
resolve:
    paged_dispatch lookup
    enter_fn
    mov r15d,ecx                 ; 0 copy, 1 envelope, 2 borrow, 3 exact
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov qword [r12+Cache.tier],1
    call find_ram
    mov rbx,rax
    cmp r15d,3
    jne .any
    cmp r11,r14
    je .ram
    xor ebx,ebx
    lea r11,[r14-1]              ; disk candidate must be exactly r14
.any:
    cmp qword [r12+Cache.files],0
    je .ram
    cmp r11,r14
    jae .ram
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    mov rcx,r11
    call disk_candidate
    test rax,rax
    js .ram
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    mov rcx,rax
    call read_verified
    test rax,rax
    jz .ram
    mov rdi,r12
    mov rsi,[r12+Cache.scratch]
    call install
    mov qword [r12+Cache.tier],2
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    call find_ram
    jmp .done
.ram:
    mov rax,rbx
.done:
    leave_fn

; Submit a kernel read-ahead hint without blocking on payload validation.
cc_prefetch:
    paged_dispatch prefetch
    enter_fn
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    call find_ram
    cmp r11,r14
    jae .skip
    mov rdi,r12
    mov rsi,r13
    mov rdx,r14
    mov rcx,r11
    call disk_candidate
    test rax,rax
    js .skip
    mov rdi,rax
    xor esi,esi
    mov rdx,[r12+Cache.limit]
    mov eax,187
    syscall
    mov rbx,rax
    mov eax,3
    syscall
    xor eax,eax
    test rbx,rbx
    setns al
    jmp .done
.skip:
    xor eax,eax
.done:
    leave_fn

; cc_schedule(cache, spans[], count, max_hints). Queue is in deadline order.
cc_schedule:
    enter_fn
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    mov r15,rcx
    xor ebx,ebx
.next:
    test r14,r14
    jz .done
    cmp rbx,r15
    jae .done
    mov rdi,r12
    mov rsi,[r13]
    mov rdx,[r13+8]
    call cc_prefetch
    add rbx,rax
    add r13,16
    dec r14
    jmp .next
.done:
    mov rax,rbx
    leave_fn

; Persist an explicit RAM checkpoint, e.g. after a peer fetch.
global cc_flush
cc_flush:
    paged_dispatch flush
    enter_fn
    mov r12,rdi
    mov r13,rdx
    cmp qword [r12+Cache.files],0
    je .bad
    call find_ram
    test rax,rax
    jz .bad
    cmp [rax+Record.count],r13
    jne .bad
    mov rsi,rax
    mov rdi,r12
    call persist
    jmp .done
.bad:
    mov rax,-22
.done:
    mov [r12+Cache.status],rax
    leave_fn
