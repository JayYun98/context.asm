Q4_PROFILE ?= legacy
STATUS_SUFFIX := $(if $(filter 1,$(Q4_SAVE_STATUS)),-status)
UPSTREAM := build/upstream
TEST := test_abi.py
CORE := $(abspath ../build/context.o)
MODE := ram
ifeq ($(FIXTURE),1)
MODE := disk-fixture
FLAGS := -DQ4_DISK -DQ4_FIXTURE
else ifneq ($(filter 1,$(Q4_DISK) $(Q4_PAGED)),)
MODE := disk
FLAGS := -DQ4_DISK
DOMAIN := context.domain check-domain
endif
ifeq ($(Q4_PAGED),1)
CORE := $(abspath ../build/libcontext-paged.a)
MODE := $(subst disk,paged,$(MODE))
FLAGS += -DQ4_PAGED
endif
ifeq ($(Q4_PROFILE),prefix)
Q4_SLOTS ?= 2
ifeq ($(Q4_PAGED),1)
ifneq ($(Q4_SLOTS),2)
$(error The paged prefix build requires Q4_SLOTS=2)
endif
ifneq ($(Q4_QSA),1)
$(error The paged prefix build requires Q4_QSA=1)
endif
ifeq ($(ABI_PREFETCH),1)
$(error The paged prefix build does not support async prefetch)
endif
endif
ifneq ($(strip $(SASS_DEFINES) $(GGML_COMMON)),)
$(error Q4_PROFILE=prefix requires the default SM86 engine)
endif
TEST_ARG := $(Q4_SLOTS)
UPSTREAM := build/upstream-prefix
OUT := build/prefix-$(MODE)-$(Q4_SLOTS)$(STATUS_SUFFIX)$(if $(filter 1,$(Q4_QSA)),-qsa)$(if $(filter 1,$(Q4_AUDIT)),-audit)
FLAGS += -DSERVE_PREFIX -DQ4_SLOTS=$(Q4_SLOTS) -I$(CURDIR)/ -I$(abspath $(OUT))/
TEST := test_prefix.py
ifneq ($(filter disk paged,$(MODE)),)
DOMAIN := $(OUT)/prefix.domain
endif
else ifeq ($(Q4_PROFILE),legacy)
OUT := build/$(MODE)$(STATUS_SUFFIX)
ifneq ($(DOMAIN),)
FLAGS += -I$(CURDIR)/
endif
else
$(error Unknown Q4_PROFILE)
endif
ifeq ($(Q4_QSA),1)
ifneq ($(Q4_PROFILE),prefix)
$(error Q4_QSA requires Q4_PROFILE=prefix)
endif
FLAGS += -DQ4_QSA
endif
ifeq ($(Q4_AUDIT),1)
ifneq ($(Q4_PROFILE),prefix)
$(error Q4_AUDIT requires Q4_PROFILE=prefix)
endif
ifeq ($(MODE),ram)
$(error Q4_AUDIT requires a disk or fixture build)
endif
ifeq ($(Q4_SAVE_STATUS),1)
$(error Q4_AUDIT and Q4_SAVE_STATUS are separate diagnostics)
endif
FLAGS += -DQ4_AUDIT
endif
ifeq ($(Q4_SAVE_STATUS),1)
FLAGS += -DQ4_SAVE_STATUS
TEST := test_save_status.py
TEST_ARG := $(Q4_PROFILE)
endif
ENGINE := $(UPSTREAM)/00-engine/kernels/sm86/qwen35-moe
ABI := $(UPSTREAM)/00-engine/runtime/http-server
BIN := $(OUT)/qwen35
MOCK := $(OUT)/mock

.PHONY: all test check-domain
all: $(BIN)

check-domain:
	test "$$(wc -c < context.domain)" -eq 32

$(OUT)/prefix.domain: context.domain check-domain | $(OUT)
	python3 -c 'import hashlib, sys; sys.stdout.buffer.write(hashlib.sha256(b"llm.asm/27dd4b6/qwen4/prefix/v1:" + sys.stdin.buffer.read()).digest())' < $< > $@

$(OUT):
	mkdir -p $@

DEPS := context_q4.inc $(ENGINE)/serve_abi.inc $(wildcard $(ENGINE)/serve_prefix.inc)

$(BIN): $(ENGINE)/main.asm $(DEPS) $(CORE) $(DOMAIN) | $(OUT)
ifeq ($(Q4_PROFILE),legacy)
	cp context_q4.inc $(ENGINE)/
endif
	$(MAKE) -C $(ENGINE) BUILD=build-$(notdir $(OUT)) ASMFLAGS="$(FLAGS)" \
		CONTEXT_OBJ=$(CORE) CONTEXT_INC="$(abspath context_q4.inc $(filter %.domain,$(DOMAIN)))"
	cp $(ENGINE)/build-$(notdir $(OUT))/qwen35 $@

$(MOCK): mock.asm mock_prefix.inc $(DEPS) $(CORE) $(DOMAIN) | $(OUT)
	nasm -Werror -f elf64 -I$(ENGINE)/ -I$(ABI)/ $(FLAGS) -o $@.o mock.asm
	ld -static -nostdlib -z noexecstack -o $@ $@.o $(CORE)

test: $(MOCK)
ifeq ($(Q4_AUDIT)$(Q4_PAGED),11)
	$(MAKE) -f regions.mk test-qsa-audit
else ifeq ($(Q4_AUDIT),1)
	python3 -B ../tests/qwen4_switch.py $(MOCK) --mock --audit --steps 3 > $(OUT)/audit.jsonl
	python3 -B ../tests/qwen4_switch.py $(MOCK) --mock --audit --steps 3 --cancel-after 1 > $(OUT)/cancel.jsonl
else
	python3 -B $(TEST) $(MOCK) $(MODE) $(TEST_ARG)
endif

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
