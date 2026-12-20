.PHONY: all test check clean
all: build/BOOTX64.EFI

build:
	mkdir -p $@

build/%.obj: %.asm cache.inc | build
	nasm -Wall -Werror -f win64 -o $@ $<

build/BOOTX64.EFI: build/smoke.obj build/cache.obj
	ld -mi386pep --subsystem 10 --image-base 0 --entry efi_main --enable-reloc-section --no-insert-timestamp -o $@ $^

test check: all
	python3 test.py

clean:
	-rm build/BOOTX64.EFI build/cache.obj build/smoke.obj
