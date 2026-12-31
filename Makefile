NASM ?= nasm
LD ?= ld
PREFIX ?= /usr/local
BINDIR ?= $(PREFIX)/bin
LIBDIR ?= $(PREFIX)/lib
INCLUDEDIR ?= $(PREFIX)/include
TOOLROOT = $(DESTDIR)$(LIBDIR)/context-asm
.PHONY: all test demo install test-abi
all: build/libcontext.a build/libcontext.so build/ctx-peer

demo: build/libcontext.so
	python3 -B examples/prefix.py

build:
	mkdir -p $@

build/context.o: src/context.asm $(wildcard src/*.inc) | build
	$(NASM) -I src/ -Wall -Werror -f elf64 $< -o $@

build/ds41-read.o: experimental/deepseek/read.asm | build
	$(NASM) -Wall -Werror -f elf64 $< -o $@

build/libcontext.a: build/context.o
	$(AR) rcs $@ $<

build/libcontext.so.1: build/context.o
	$(LD) -shared -soname libcontext.so.1 -Bsymbolic -z defs -z noexecstack -o $@ $<

build/libcontext.so: build/libcontext.so.1
	ln -sfn libcontext.so.1 $@

PAGED_FLAGS := -std=c11 -D_GNU_SOURCE -I. -O3 -Wall -Wextra -Werror -ffreestanding \
	-fno-stack-protector -fno-builtin -fPIC -fvisibility=hidden
PAGED_OBJECTS := build/context.o build/pages.o build/paged-store.o build/paged-storage.o \
	build/paged-async.o build/paged-io.o build/paged-device.o \
	build/paged-tiering.o build/paged-policy.o

build/paged-%.o: paged/%.c paged.h context.h $(wildcard paged/*.h) | build
	$(CC) $(PAGED_FLAGS) -c $< -o $@

build/pages.o: paged/pages.asm | build
	$(NASM) -Wall -Werror -f elf64 $< -o $@

build/libcontext-paged.a: $(PAGED_OBJECTS)
	$(AR) rcs $@ $^

build/libcontext-paged.so.1: $(PAGED_OBJECTS)
	$(LD) -shared -soname libcontext-paged.so.1 -Bsymbolic -z defs -z noexecstack -o $@ $^

build/libcontext-paged.so: build/libcontext-paged.so.1
	ln -sfn libcontext-paged.so.1 $@

.PHONY: paged test-paged test-ring test-python test-rust test-cert test-report test-tiering test-cuda \
	test-sessions test-slots test-session-report
paged: build/libcontext-paged.a build/libcontext-paged.so

test-python: paged
	PYTHONPATH=bindings/python python3 -B tests/test_sessions.py -v
	PYTHONPATH=bindings/python python3 -B tests/test_paged_format.py -v
	PYTHONPATH=bindings/python python3 -B tests/test_bindings.py -v
	PYTHONPATH=bindings/python python3 -B tests/test_admin.py -v
	PYTHONPATH=bindings/python python3 -B tests/test_top.py -v

test-rust: paged
	cargo test --offline --manifest-path bindings/rust/Cargo.toml --target-dir build/rust

.PHONY: check check-native check-repo benchmark-data
check: check-repo test-report
	$(MAKE) -s -C llm-asm test-replay
	python3 -B benchmarks/cpu-v1/summarize.py
	python3 -B benchmarks/qwen4-baseline/summarize.py
	python3 -B benchmarks/qwen4/summarize.py
	python3 -B benchmarks/deepseek/test_compare.py -v

check-native: test test-abi test-paged test-python test-index

.PHONY: check-v1 test-installed test-calibration
check-v1: check-native test-installed test-calibration

test-calibration:
	python3 -B benchmarks/calibration/test_calibrate.py -v
	python3 -B benchmarks/calibration/test_agent_replay.py -v

test-installed: build/libcontext.a build/libcontext.so paged
	python3 -B tests/test_install.py

.PHONY: test-index test-connectors test-gpu-resume
test-index: paged
	$(MAKE) -s -C rdma test test-shared
	PYTHONPATH=bindings/python python3 -B tests/test_index.py -v

test-connectors: paged
	PYTHONPATH=connectors:bindings/python:$(PYTHONPATH) python3 -B -m unittest discover -s tests/connectors -v

test-gpu-resume:
	python3 -B tests/gpu_resume.py "$(MODEL)" $(if $(GPU_CONTAINER),--container "$(GPU_CONTAINER)")

check-repo:
	python3 -B tests/check_repo.py

benchmark-data:
	python3 -B benchmarks/recorded.py

test-cert: benchmark-data
	python3 -B tests/test_cert.py -v
	@for file in build/recorded/prompts/receipts/*.json build/recorded/prompts/prefix/*.json; do tools/ctx check "$$file" || exit 1; done

test-report: test-cert test-session-report
	python3 -B benchmarks/prompts/report.py --check-docs --full-grid --request-seconds 32400

test-session-report: benchmark-data
	python3 -B benchmarks/sessions/report.py --recorded
	python3 -B benchmarks/deepseek/verify_gpu.py build/recorded/deepseek/4090.json

test-sessions: paged
	test -f "$(MODEL)" && test -x build/ctx-llama
	python3 -B tests/session_integration.py "$(MODEL)" $(if $(OTHER_MODEL),"$(OTHER_MODEL)")

test-slots: paged
	test -f "$(MODEL)" && test -x "$(SERVER)"
	python3 -B tests/slot_restart.py "$(SERVER)" "$(MODEL)"

test-ring: build/paged-io.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -I. tests/test_paged_io.c $< -o build/test-ring
	build/test-ring

test-tiering: paged
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_tiering.c build/libcontext-paged.a -o build/test-tiering
	build/test-tiering

NVCC ?= nvcc
test-cuda: paged
	$(NVCC) -std=c++17 -I. paged/cuda.cu tests/cuda/test_tiering.cu build/libcontext-paged.a -o build/test-tiering-cuda
	build/test-tiering-cuda

test-paged: paged test-tiering
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged_abi.c -Lbuild -lcontext-paged -o build/test-paged-abi
	LD_LIBRARY_PATH=build build/test-paged-abi
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged.c -Lbuild -lcontext-paged -o build/test-paged
	LD_LIBRARY_PATH=build build/test-paged
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged_disk.c build/libcontext-paged.a -o build/test-paged-disk
	build/test-paged-disk
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged_async.c build/libcontext-paged.a -o build/test-paged-async
	build/test-paged-async
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged_device.c build/libcontext-paged.a -o build/test-paged-device
	build/test-paged-device
	$(CC) $(PAGED_FLAGS) -include tests/storage_fault.h -c paged/storage.c -o build/storage-fault.o
	$(CC) -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_paged_crash.c build/storage-fault.o build/libcontext-paged.a -o build/test-paged-crash
	build/test-paged-crash
	$(CC) -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_regions.c build/storage-fault.o build/libcontext-paged.a -o build/test-regions
	build/test-regions
	$(CC) $(PAGED_FLAGS) -include benchmarks/qwen4/host_profile.h -c paged/store.c -o build/store-fill.o
	$(CC) -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_page_fill.c build/store-fill.o build/storage-fault.o build/libcontext-paged.a -o build/test-page-fill
	build/test-page-fill
	$(CC) -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_write_runs.c build/storage-fault.o build/libcontext-paged.a -o build/test-write-runs
	build/test-write-runs
	$(CC) $(PAGED_FLAGS) -include tests/storage_fault.h -c paged/store.c -o build/store-reuse.o
	$(CC) -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -Werror -I. tests/test_frame_reuse.c build/store-reuse.o build/storage-fault.o build/libcontext-paged.a -o build/test-frame-reuse
	build/test-frame-reuse

build/test-paged-ring: tests/test_paged_async.c build/libcontext-paged.a
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -DREQUIRE_RING -static -I. $^ -o $@

.PHONY: install-license
install-license: LICENSE
	install -d "$(DESTDIR)$(PREFIX)/share/licenses/context-asm"
	install -m 644 LICENSE "$(DESTDIR)$(PREFIX)/share/licenses/context-asm/LICENSE"

install: build/libcontext.a build/libcontext.so install-license
	install -Dm644 context.h "$(DESTDIR)$(INCLUDEDIR)/context.h"
	install -Dm644 build/libcontext.a "$(DESTDIR)$(LIBDIR)/libcontext.a"
	install -Dm755 build/libcontext.so.1 "$(DESTDIR)$(LIBDIR)/libcontext.so.1"
	ln -sfn libcontext.so.1 "$(DESTDIR)$(LIBDIR)/libcontext.so"

.PHONY: install-paged install-tools
install-paged: paged install-license
	install -Dm644 -t "$(DESTDIR)$(INCLUDEDIR)" context.h paged.h
	install -Dm644 paged/cuda.h "$(DESTDIR)$(INCLUDEDIR)/paged/cuda.h"
	install -Dm644 build/libcontext-paged.a "$(DESTDIR)$(LIBDIR)/libcontext-paged.a"
	install -Dm755 build/libcontext-paged.so.1 "$(DESTDIR)$(LIBDIR)/libcontext-paged.so.1"
	ln -sfn libcontext-paged.so.1 "$(DESTDIR)$(LIBDIR)/libcontext-paged.so"

# Keep Python modules private. The same relative layout works with DESTDIR and
# with an unprivileged PREFIX, without installing anything into site-packages.
install-tools: install-paged
	install -d "$(DESTDIR)$(BINDIR)" "$(TOOLROOT)/build"
	install -Dm755 tools/ctx "$(TOOLROOT)/tools/ctx"
	install -Dm644 -t "$(TOOLROOT)/tools" tools/ctx_*.py
	install -Dm644 -t "$(TOOLROOT)/bindings/python/context_asm" bindings/python/context_asm/*.py
	ln -sfn ../../libcontext-paged.so.1 "$(TOOLROOT)/build/libcontext-paged.so.1"
	ln -srfn "$(TOOLROOT)/tools/ctx" "$(DESTDIR)$(BINDIR)/ctx"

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

.PHONY: integration integration-paged integration-prefix
integration-prefix: build/context.o
	$(MAKE) -s -C llm-asm Q4_PROFILE=prefix Q4_SLOTS=2 test all test-disk
	$(MAKE) -s -C llm-asm Q4_PROFILE=prefix Q4_SLOTS=2 Q4_SAVE_STATUS=1 test-disk
	python3 -B tests/qwen4_switch.py llm-asm/build/prefix-disk-fixture-2/mock --mock --steps 3 > build/q4-mock-switch.jsonl
	$(MAKE) -s -C llm-asm Q4_PROFILE=prefix Q4_SLOTS=2 FIXTURE=1 Q4_QSA=1 test all
	$(MAKE) -s -C llm-asm Q4_PROFILE=prefix Q4_SLOTS=2 FIXTURE=1 Q4_QSA=1 Q4_AUDIT=1 test all

integration-paged: all paged
	$(MAKE) -s -C llm-asm test test-disk
	$(MAKE) -s -C llm-asm test-paged test-replay
	PYTHONPATH=bindings/python Q4_PAGED=1 python3 -B tests/test_async_abi.py -v
	PYTHONPATH=bindings/python python3 -B tests/test_paged_q4.py -v

integration: all
	$(MAKE) -s -C llm-asm test all test-scheduler
	$(MAKE) -s -C llm-asm test-disk
	python3 -B tests/test_async_abi.py -v
	python3 -B tests/test_pipeline.py -v
