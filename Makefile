NASM ?= nasm
LD ?= ld
.PHONY: all test
all: build/context.o build/libcontext.so build/ctx-peer

build:
	mkdir -p $@

build/context.o: src/context.asm $(wildcard src/*.inc) | build
	$(NASM) -I src/ -Wall -Werror -f elf64 $< -o $@

build/libcontext.so: build/context.o
	$(LD) -shared -Bsymbolic -z defs -z noexecstack -o $@ $<

build/ctx-peer: src/bridge.asm build/context.o
	$(NASM) -Wall -Werror -f elf64 $< -o build/bridge.o
	$(LD) -static -nostdlib -z noexecstack -o $@ build/bridge.o build/context.o

test: all
	python3 -B tests/test_context.py -v

.PHONY: integration
integration: all
	$(MAKE) -s -C llm-asm test all test-scheduler
	$(MAKE) -s -C llm-asm test-disk
	python3 -B tests/test_pipeline.py -v
