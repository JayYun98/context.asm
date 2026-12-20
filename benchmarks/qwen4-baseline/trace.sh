#!/bin/sh
set -eu
cd build/trace
python3 trace.py
eng=../../llm-asm/build/upstream/00-engine/kernels/sm86/qwen35-moe
obj=$eng/build-disk
nasm -Werror -f elf64 -DQ4_DISK -I./ -I../../llm-asm/ -I$eng/ -I$obj/ -I$eng/../../../runtime/http-server/ -I$eng/../dense/ -I$eng/../../../../shared/ "$eng/main.asm" -o trace.o
ld -static -nostdlib -z noexecstack -o q4trace trace.o "$obj/kernels.o" "$obj/nvrm.o" "$obj/math.o" "$obj/syscalls.o" "$obj/tokenizer.o" "$obj/pretok.o" ../context.o
nm q4trace | grep record_word
