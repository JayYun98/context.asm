NASM ?= nasm
LD ?= ld
PREFIX ?= /usr/local
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
.PHONY: all test demo install test-abi
all: build/libcontext.a build/libcontext.so build/ctx-peer

demo: build/libcontext.so
	python3 -B examples/prefix.py

build:
	mkdir -p $@

build/context.o: src/context.asm $(wildcard src/*.inc) | build
	$(NASM) -I src/ -Wall -Werror -f elf64 $< -o $@

build/ds41-read.o: ds41/read.asm | build
	$(NASM) -Wall -Werror -f elf64 $< -o $@

build/libcontext.a: build/context.o
	$(AR) rcs $@ $<

build/libcontext.so.1: build/context.o
	$(LD) -shared -soname libcontext.so.1 -Bsymbolic -z defs -z noexecstack -o $@ $<

build/libcontext.so: build/libcontext.so.1
	ln -sfn libcontext.so.1 $@

install: build/libcontext.a build/libcontext.so
	install -Dm644 context.h "$(DESTDIR)$(INCLUDEDIR)/context.h"
	install -Dm644 build/libcontext.a "$(DESTDIR)$(LIBDIR)/libcontext.a"
	install -Dm755 build/libcontext.so.1 "$(DESTDIR)$(LIBDIR)/libcontext.so.1"
	ln -sfn libcontext.so.1 "$(DESTDIR)$(LIBDIR)/libcontext.so"

test-abi: build/libcontext.a build/libcontext.so
	$(CC) -std=c11 -Wall -Wextra -Werror -I. tests/abi.c -Lbuild -lcontext -o build/test-abi
	LD_LIBRARY_PATH=build build/test-abi
	python3 -B tests/test_format.py -v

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
