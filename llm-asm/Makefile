ENGINE := build/upstream/00-engine/kernels/sm86/qwen35-moe
ABI := build/upstream/00-engine/runtime/http-server
CORE := $(abspath ../build/context.o)
MODE := ram
ifeq ($(FIXTURE),1)
MODE := disk-fixture
FLAGS := -DQ4_DISK -DQ4_FIXTURE
else ifneq ($(filter 1,$(Q4_DISK) $(Q4_PAGED)),)
MODE := disk
FLAGS := -DQ4_DISK -I$(CURDIR)/
DOMAIN := context.domain check-domain
endif
ifeq ($(Q4_PAGED),1)
CORE := $(abspath ../build/libcontext-paged.a)
MODE := $(subst disk,paged,$(MODE))
FLAGS += -DQ4_PAGED
endif
OUT := build/$(MODE)
BIN := $(OUT)/qwen35
MOCK := $(OUT)/mock

.PHONY: all test check-domain
all: $(BIN)

check-domain:
	test "$$(wc -c < context.domain)" -eq 32

$(OUT):
	mkdir -p $@

$(BIN): $(ENGINE)/main.asm $(ENGINE)/serve_abi.inc context_q4.inc $(CORE) $(DOMAIN) | $(OUT)
	cp context_q4.inc $(ENGINE)/
	$(MAKE) -C $(ENGINE) BUILD=build-$(MODE) ASMFLAGS="$(FLAGS)" CONTEXT_OBJ=$(CORE)
	cp $(ENGINE)/build-$(MODE)/qwen35 $@

$(MOCK): mock.asm context_q4.inc $(ENGINE)/serve_abi.inc $(CORE) $(DOMAIN) | $(OUT)
	nasm -Werror -f elf64 -I$(ENGINE)/ -I$(ABI)/ $(FLAGS) -o $@.o mock.asm
	ld -static -nostdlib -z noexecstack -o $@ $@.o $(CORE)

test: $(MOCK)
	python3 -B test_abi.py $(MOCK) $(MODE)

.PHONY: test-disk test-replay test-paged
test-disk:
	$(MAKE) FIXTURE=1 test all

test-paged:
	$(MAKE) -C .. paged
	$(MAKE) FIXTURE=1 Q4_PAGED=1 test all

test-replay:
	$(MAKE) -C .. benchmark-data
	python3 -B test_4090.py -v

SCHED := build/scheduler
.PHONY: test-scheduler
test-scheduler: build/context-scheduler.so
	python3 -B test_scheduler.py

build/context-scheduler.so: scheduler.asm $(CORE) $(SCHED)/scheduler.asm $(wildcard $(SCHED)/*.inc)
	$(MAKE) -C $(SCHED) build/scheduler.o
	nasm -Werror -f elf64 -I$(SCHED)/ scheduler.asm -o build/adapter.o
	ld -shared -Bsymbolic -z defs -z noexecstack -o $@ build/adapter.o $(SCHED)/build/scheduler.o $(CORE)
