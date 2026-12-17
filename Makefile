NASM ?= nasm
LD ?= ld
.PHONY: all test demo
all: build/context.o build/libcontext.so build/ctx-peer

demo: build/libcontext.so
	python3 -B examples/prefix.py

build:
	mkdir -p $@

build/context.o: src/context.asm $(wildcard src/*.inc) | build
	$(NASM) -I src/ -Wall -Werror -f elf64 $< -o $@

build/ds41-read.o: ds41/read.asm | build
	$(NASM) -Wall -Werror -f elf64 $< -o $@

build/libcontext.so: build/context.o
	$(LD) -shared -Bsymbolic -z defs -z noexecstack -o $@ $<

build/ctx-peer: src/bridge.asm build/context.o src/limits.inc
	$(NASM) -I src/ -Wall -Werror -f elf64 $< -o build/bridge.o
	$(LD) -static -nostdlib -z noexecstack -o $@ build/bridge.o build/context.o

build/libexperts.so: src/experts.asm | build
	$(NASM) -Wall -Werror -f elf64 $< -o build/experts.o
	$(LD) -shared -z defs -z noexecstack -o $@ build/experts.o

test: all build/libexperts.so
	python3 -B tests/test_context.py -v
	python3 -B tests/test_async.py -v
	python3 -B tests/test_experts.py -v

.PHONY: integration
integration: all
	$(MAKE) -s -C llm-asm test all test-scheduler
	$(MAKE) -s -C llm-asm test-disk
	python3 -B tests/test_async_abi.py -v
	python3 -B tests/test_pipeline.py -v
