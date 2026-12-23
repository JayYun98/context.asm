; Word-wise FNV-style corruption check. Not authentication.
digest:
    call .init
    jmp .words
.init:
    mov rax,0xcbf29ce484222325
    mov r8,0x100000001b3
    mov rcx,[rdi+Record.size]
    sub rcx,72
    mov edx,8
.head:
    xor rax,[rdi]
    imul rax,r8
    add rdi,8
    dec edx
    jnz .head
    add rdi,8
    ret
.words:
    cmp rcx,8
    jb .tail
    xor rax,[rdi]
    imul rax,r8
    add rdi,8
    sub rcx,8
    jmp .words
.tail:
    test rcx,rcx
    jz .done
    movzx edx,byte [rdi]
    xor rax,rdx
    imul rax,r8
    inc rdi
    dec rcx
    jmp .tail
.done:
    ret

; rdi = prepared record, r10 = payload destination, r11 = external source.
; Header and IDs occupy whole words here. Preserve v1's byte order and
; final partial word by letting the ordinary digest finish the remainder.
digest_copy:
    call digest.init
.prefix:
    xor rax,[rdi]
    imul rax,r8
    add rdi,8
    sub rcx,8
    cmp rdi,r10
    jb .prefix
.copy:
    cmp rcx,32
    jb .rest
%assign digest_off 0
%rep 4
    mov r9,[r11+digest_off]
    mov [rdi+digest_off],r9
    xor rax,r9
    imul rax,r8
%assign digest_off digest_off+8
%endrep
%undef digest_off
    add rdi,32
    add r11,32
    sub rcx,32
    jmp .copy
.rest:
    mov rsi,r11
    mov r10,rdi
    mov rdx,rcx
    rep movsb
    mov rdi,r10
    mov rcx,rdx
    jmp digest.words

; rdi=cache, rsi=at least 80 bytes. Check sizes before any variable read.
check_header:
    mov rax,MAGIC
    cmp [rsi+Record.magic],rax
    jne .bad
    cmp qword [rsi+Record.reserved],0
    jne .bad
    mov rax,[rsi+Record.count]
    dec rax
    cmp rax,MAX_IDS-1
    ja .bad
    mov rcx,[rsi+Record.bytes]
    test rcx,rcx
    jz .bad
    cmp rcx,[rdi+Cache.limit]
    ja .bad
    lea rax,[rcx+rax*4+Record_size+4]
    cmp rax,[rdi+Cache.limit]
    ja .bad
    cmp [rsi+Record.size],rax
    jne .bad
    lea rdi,[rdi+Cache.domain]
    lea rsi,[rsi+Record.domain]
    mov ecx,4
    repe cmpsq
    jne .bad
    ret
.bad:
    xor eax,eax
    ret

cc_import:
    cmp rdx,Record_size
    jb .fail
    enter_fn
    mov r12,rdi
    mov r13,rsi
    mov r14,rdx
    call check_header
    cmp rax,r14
    jne .bad
    mov rdi,r13
    call digest
    cmp [r13+Record.digest],rax
    jne .bad
    mov rdi,[r12+Cache.pager]
    test rdi,rdi
    jz .ordinary
    mov rsi,r13
    xor edx,edx
    mov rax,[rdi+Backend.ops]
    call [rax+Methods.save]
    leave_fn
.ordinary:
    mov rdi,r12
    mov rsi,r13
    call install
    mov eax,1
    leave_fn
.bad:
    xor eax,eax
    leave_fn
.fail:
    xor eax,eax
    ret
