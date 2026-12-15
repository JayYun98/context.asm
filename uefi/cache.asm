bits 64
default rel
%include "cache.inc"

struc slot
    .crc:     resd 1
    .magic:   resd 1
    .gen:     resq 1
    .len:     resq 1
    .padding: resb BLOCK - 24
endstruc

section .rdata
marker: db 'context.asm/P6/scratch/v1', 0, '9feb27ad-3932-4cd2-be1a-915a384b6ffa'
        times BLOCK - ($ - marker) db 0
large_marker: db 'context.asm/P6/scratch/v1/512MiB', 0, '2d0fc4e8-537f-47bd-b715-5469ac43c614'
        times BLOCK - ($ - large_marker) db 0

%define CHUNK 65536
%define VERIFY 0
%define STORE  1
%define LOAD   2

section .bss align=512
a: resb slot_size
b: resb slot_size
buffer: resb CHUNK
slot_b_lba: resq 1
capacity: resq 1

section .text
global cache_probe, cache_read, cache_write

; Keep the same MediaId from the signature read through the last write.
; Each call site reserves 32 bytes of shadow space and a fifth argument.
%macro transfer 4
    mov rcx, rbx
    mov edx, ebp
    mov r8, %2
    mov r9, %3
    lea rax, [%4]
    mov [rsp + 32], rax
    call [rbx + %1]
    test rax, rax
    jnz .io_error
%endmacro

%macro flush 0
    mov rcx, rbx
    call [rbx + IO_FLUSH]
    test rax, rax
    jnz .io_error
%endmacro

cache_probe:
    mov eax, 2
    jmp access
cache_write:
    mov eax, 1
    jmp access
cache_read:
    xor eax, eax
access:
    push rbp
    push rbx
    push rsi
    push rdi
    push r12
    push r13
    push r14
    push r15
    sub rsp, 56
    mov r14d, eax
    mov rbx, rcx
    mov r12, rdx
    mov r13, r8
    test rbx, rbx
    jz .unsafe
    mov rax, [rbx + IO_MEDIA]
    test rax, rax
    jz .unsafe
    cmp byte [rax + PRESENT], 1
    jne .unsafe
    cmp byte [rax + PARTITION], 0
    jne .unsafe
    cmp byte [rax + READ_ONLY], 0
    jne .unsafe
    cmp dword [rax + BLOCK_SIZE], BLOCK
    jne .unsafe
    lea rdi, [marker]
    mov qword [slot_b_lba], SMALL_B
    mov qword [capacity], SMALL_MAX
    cmp qword [rax + LAST_LBA], SMALL_LAST
    je .alignment
    cmp qword [rax + LAST_LBA], LARGE_LAST
    jne .unsafe
    lea rdi, [large_marker]
    mov qword [slot_b_lba], LARGE_B
    mov qword [capacity], LARGE_MAX
.alignment:
    mov ecx, [rax + IO_ALIGN]
    cmp ecx, BLOCK
    ja .unsafe
    lea edx, [rcx - 1]
    test ecx, edx
    jnz .unsafe
    mov ebp, [rax + MEDIA_ID]
    transfer IO_READ, 0, BLOCK, buffer
    lea rsi, [buffer]
    mov ecx, BLOCK / 8
    repe cmpsq
    jne .unsafe
    xor eax, eax
    cmp r14d, 2
    je .done
    test r13, r13
    jz .size
    test r12, r12
    jz .size
    mov rax, r12
    add rax, r13
    jc .size
    test r14d, r14d
    jz .scan
    cmp r13, [capacity]
    ja .size

.scan:
    lea r15, [a]
    mov esi, SLOT_A
    call validate
    test rax, rax
    jnz .io_error
    lea r15, [b]
    mov rsi, [slot_b_lba]
    call validate
    test rax, rax
    jnz .io_error
    mov rax, [a + slot.gen]
    cmp rax, [b + slot.gen]
    jb .target_a
    ja .target_b
    test rax, rax
    jnz .corrupt
.target_a:
    mov rax, [b + slot.gen]
    lea r15, [b]
    lea rdi, [a]
    mov esi, SLOT_A
    mov r10, [slot_b_lba]
    jmp .selected
.target_b:
    lea r15, [a]
    lea rdi, [b]
    mov rsi, [slot_b_lba]
    mov r10d, SLOT_A
.selected:
    test r14d, r14d
    jnz .store
    test rax, rax
    jz .miss
    mov rax, [r15 + slot.len]
    cmp r13, rax
    jb .size
    mov rsi, r10
    mov eax, LOAD
    call stream
    test rax, rax
    jnz .io_error
    mov rax, [r15 + slot.len]
    jmp .done

.store:
    inc rax
    jz .corrupt
    mov r15, rdi
    mov r10, rax
    xor eax, eax
    mov ecx, BLOCK / 8
    rep stosq
    mov dword [r15 + slot.magic], 'P6v1'
    mov [r15 + slot.gen], r10
    mov [r15 + slot.len], r13
    mov r14, rsi
.invalidate:
    lea rdi, [buffer]
    mov ecx, BLOCK / 8
    xor eax, eax
    rep stosq
    transfer IO_WRITE, r14, BLOCK, buffer
    flush
    mov rsi, r14
    mov eax, STORE
    call stream
    test rax, rax
    jnz .io_error
    flush
.commit:
    transfer IO_WRITE, r14, BLOCK, r15
    flush
    mov rax, r13
    jmp .done
.miss:
    mov eax, [a + slot.magic]
    or eax, [b + slot.magic]
    jnz .corrupt
    mov rax, CACHE_EMPTY
    jmp .done
.unsafe:
    mov rax, CACHE_UNSAFE
    jmp .done
.size:
    mov rax, CACHE_SIZE
    jmp .done
.io_error:
    mov rax, CACHE_IO
    jmp .done
.corrupt:
    mov rax, CACHE_CORRUPT
.done:
    add rsp, 56
    pop r15
    pop r14
    pop r13
    pop r12
    pop rdi
    pop rsi
    pop rbx
    pop rbp
    ret

validate:
    sub rsp, 56
    transfer IO_READ, rsi, BLOCK, r15
    lea rdi, [r15]
    mov ecx, BLOCK / 8
    xor eax, eax
    repe scasq
    je .ok
    cmp dword [r15 + slot.magic], 'P6v1'
    jne .bad
    cmp qword [r15 + slot.gen], 0
    je .bad
    mov r11, [r15 + slot.len]
    test r11, r11
    jz .bad
    cmp r11, [capacity]
    ja .bad
    mov eax, VERIFY
    call stream
    cmp rax, CACHE_CORRUPT
    jne .io_error
.bad:
    mov qword [r15 + slot.gen], 0
    mov dword [r15 + slot.magic], -1
.ok:
    xor eax, eax
.io_error:
    add rsp, 56
    ret

%define running_crc dword [rsp + 40]
%define chunk_len   dword [rsp + 44]
%define next_lba    qword [rsp + 48]

stream:
    push r12
    push r13
    push r14
    sub rsp, 64
    mov r14d, eax
    inc rsi
    mov next_lba, rsi
    mov r13, [r15 + slot.len]
    mov eax, -1
    lea rdx, [r15 + 4]
    mov ecx, BLOCK - 4
    call crc_update
    mov running_crc, eax
.chunk:
    mov ecx, CHUNK
    cmp r13, rcx
    cmovb rcx, r13
    mov chunk_len, ecx
    lea r11, [rcx + BLOCK - 1]
    and r11, -BLOCK
    mov r10, next_lba
    cmp r14d, STORE
    je .write
    transfer IO_READ, r10, r11, buffer
    cmp r14d, VERIFY
    je .crc
    lea rsi, [buffer]
    mov rdi, r12
    mov ecx, chunk_len
    rep movsb
    jmp .crc
.write:
    mov rsi, r12
    lea rdi, [buffer]
    rep movsb
    mov ecx, r11d
    sub ecx, chunk_len
    xor eax, eax
    rep stosb
    transfer IO_WRITE, r10, r11, buffer
.crc:
    mov eax, running_crc
    lea rdx, [buffer]
    mov ecx, chunk_len
    call crc_update
    mov running_crc, eax
    add next_lba, CHUNK / BLOCK
    mov ecx, chunk_len
    add r12, rcx
    sub r13, rcx
    jnz .chunk
    not eax
    cmp r14d, STORE
    jne .check
    mov [r15 + slot.crc], eax
    jmp .ok
.check:
    cmp eax, [r15 + slot.crc]
    je .ok
    mov rax, CACHE_CORRUPT
    jmp .done
.ok:
    xor eax, eax
    jmp .done
.io_error:
    mov rax, CACHE_IO
.done:
    add rsp, 64
    pop r14
    pop r13
    pop r12
    ret

crc_update:
    lea r9, [crc_table]
.byte:
    movzx r8d, byte [rdx]
    xor r8b, al
    shr eax, 8
    xor eax, [r9 + r8 * 4]
    inc rdx
    dec ecx
    jnz .byte
    ret

section .rdata
crc_table:
%assign i 0
%rep 256
    %assign v i
    %rep 8
        %assign v (v >> 1) ^ ((v & 1) * 0xedb88320)
    %endrep
    dd v
    %assign i i + 1
%endrep
