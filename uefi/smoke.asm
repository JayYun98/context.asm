bits 64
default rel
%include "cache.inc"
extern cache_probe, cache_read, cache_write
global efi_main

section .data
block_guid: dd 0x964e5b21
            dw 0x6459, 0x11d2
            db 0x8e, 0x39, 0, 0xa0, 0xc9, 0x69, 0x72, 0x3b
first:      db 0, 0xff, 0x81
            times 1022 db 0x5a
first_size equ $ - first
second:     times 511 db 0xa5
            times 266 db 0
second_size equ $ - second
first_ptr:  dq first

section .bss
count:   resq 1
handles: resq 1
proto:   resq 1
large_buf: resq 1
outbuf:  resb SMALL_MAX

section .text

%macro check_call 4
    mov rcx, rbx
    lea rdx, [%2]
    mov r8, %3
    call %1
    cmp rax, %4
    jne .fail
%endmacro

%macro quit 1
    mov eax, %1
    out 0xf4, eax
    hlt
%endmacro

efi_main:
    sub rsp, 56
    mov rbp, [rdx + 96]             ; BootServices
    mov ecx, 2                      ; ByProtocol
    lea rdx, [block_guid]
    xor r8d, r8d
    lea r9, [count]
    lea rax, [handles]
    mov [rsp + 32], rax
    call [rbp + 312]                ; LocateHandleBuffer
    test rax, rax
    jnz .fail
    mov rsi, [handles]
    mov rdi, [count]
    xor ebx, ebx
.next:
    mov rcx, [rsi]
    lea rdx, [block_guid]
    lea r8, [proto]
    call [rbp + 152]                ; HandleProtocol
    test rax, rax
    jnz .fail
    mov rcx, [proto]
    call cache_probe
    cmp rax, CACHE_UNSAFE
    je .skip
    test rax, rax
    jnz .fail
    test rbx, rbx
    jnz .fail
    mov rbx, [proto]
.skip:
    add rsi, 8
    dec rdi
    jnz .next
    test rbx, rbx
    jz .unsigned
    mov rax, [rbx + IO_MEDIA]
    cmp qword [rax + LAST_LBA], LARGE_LAST
    je .large

    mov rcx, rbx
    lea rdx, [outbuf]
    mov r8d, first_size
    call cache_read
    cmp rax, CACHE_EMPTY
    je .seed
    cmp rax, CACHE_CORRUPT
    je .corrupt
    cmp rax, first_size
    je .previous
    cmp rax, second_size
    jne .fail
    lea rsi, [second]
    lea rdi, [outbuf]
    mov ecx, second_size
    repe cmpsb
    jne .fail
    quit 0x11
.previous:
    mov rsi, [first_ptr]
    lea rdi, [outbuf]
    mov ecx, first_size
    repe cmpsb
    jne .fail
    quit 0x12
.seed:
    check_call cache_write, first, 0, CACHE_SIZE
    check_call cache_write, first, LARGE_MAX+1, CACHE_SIZE
    check_call cache_write, first, SMALL_MAX+1, CACHE_SIZE
    check_call cache_write, outbuf, SMALL_MAX, SMALL_MAX
    check_call cache_write, first, first_size, first_size
    mov byte [outbuf], 0xcc
    check_call cache_read, outbuf, first_size-1, CACHE_SIZE
    cmp byte [outbuf], 0xcc
    jne .fail
    check_call cache_write, second, second_size, second_size
    quit 0x10
%define SNAPSHOT (128 << 20)
.large:
    mov ecx, 2                      ; EfiLoaderData
    mov edx, SNAPSHOT
    lea r8, [large_buf]
    call [rbp + 64]                 ; AllocatePool
    test rax, rax
    jnz .fail
    mov r12, [large_buf]
    mov rdi, r12
    xor eax, eax
    mov ecx, SNAPSHOT / 8
    rep stosq
    mov rcx, rbx
    mov rdx, r12
    mov r8d, SNAPSHOT
    call cache_read
    cmp rax, CACHE_EMPTY
    je .large_write
    cmp rax, SNAPSHOT
    jne .fail
    mov rdi, r12
    mov rax, 0x0123456789abcdef
    mov ecx, SNAPSHOT / 8 - 1
    repe scasq
    jne .fail
    cmp qword [rdi], 123
    jne .fail
    quit 0x16
.large_write:
    mov rdi, r12
    mov rax, 0x0123456789abcdef
    mov ecx, SNAPSHOT / 8 - 1
    rep stosq
    mov qword [rdi], 123
    check_call cache_write, r12, SNAPSHOT, SNAPSHOT
    quit 0x15
.unsigned:
    quit 0x13
.corrupt:
    quit 0x14
.fail:
    quit 0x1f
