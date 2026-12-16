; Linux x86-64 SysV. One slot per logical expert. Card membership is determined
; by the end of its physical slot, including a slab straddling the KV boundary.
bits 64
default rel
section .text
global cc_observe
; (slots, N, float *device_counts, card_bytes, uint64_t *resident_picks)
; Returns all picks. One epoch halves the history. Counts come from integral
; device counters read at a forward boundary, never from model logits.
cc_observe:
    xor eax,eax
    xor r9d,r9d
    test rsi,rsi
    jz .done
.loop:
    cvttss2si r10,dword [rdx]
    add rax,r10
    add [rdi+16],r10
    mov r11d,[rdi+12]
    shr r11d,1
    add r11d,r10d
    mov [rdi+12],r11d
    mov r11d,[rdi+8]
    add r11,[rdi]
    cmp r11,rcx
    ja .host
    add r9,r10
.host:
    add rdi,24
    add rdx,4
    dec rsi
    jnz .loop
.done:
    mov [r8],r9
    ret

global cc_exchange
; (resident, challenger, mapped bytes) -> 1 if their offsets were swapped.
; Require two observed uses and a 25% margin to damp ping-pong.
cc_exchange:
    xor eax,eax
    mov ecx,[rdi+8]
    cmp ecx,[rsi+8]
    jne .done
    mov r8,[rdi]
    add rcx,r8
    cmp rcx,rdx
    ja .done
    mov r9,[rsi]
    cmp r9,rdx
    jb .done
    mov ecx,[rdi+12]
    mov edx,ecx
    shr edx,2
    lea rcx,[rcx+rdx+1]
    mov edx,[rsi+12]
    cmp rdx,rcx
    jbe .done
    mov [rdi],r9
    mov [rsi],r8
    inc eax
.done:
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
