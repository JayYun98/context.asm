# make -C llm-asm -f regions.mk [FIXTURE=1] all
override Q4_PAGED := 1
REGION_MODE := $(if $(filter prefix,$(Q4_PROFILE)),-prefix)$(if $(filter 1,$(FIXTURE)),-fixture)
override OUT := build/regions$(REGION_MODE)$(if $(filter 1,$(Q4_SAVE_STATUS)),-status)$(if $(filter 1,$(Q4_QSA)),-qsa)$(if $(filter 1,$(Q4_AUDIT)),-audit)
override CORE := $(abspath build/q4-regions$(if $(filter prefix,$(Q4_PROFILE)),-prefix).o)
include Makefile
FLAGS += -DQ4_REGIONS

REGION_FLAGS := -D_GNU_SOURCE -I.. -std=c11 -O3 -Wall -Wextra -Werror -ffreestanding -fno-stack-protector -fno-builtin
PAGED := ../build/libcontext-paged.a

build/q4-adapter.o: q4_regions.c ../paged.h ../context.h | $(OUT)
	$(CC) $(REGION_FLAGS) -c $< -o $@

build/q4-policy.o: q4_policy.c ../paged.h ../context.h | $(OUT)
	$(CC) $(REGION_FLAGS) -c $< -o $@

ADAPTER := build/q4-adapter.o
ifeq ($(Q4_PROFILE),prefix)
ADAPTER += build/q4-policy.o
endif

$(CORE): $(ADAPTER) $(PAGED)
	$(LD) -r -o $@ $(ADAPTER) --whole-archive $(PAGED) --no-whole-archive


.PHONY: test-qsa-audit
QSA_MOCK := FIXTURE=1 Q4_PROFILE=prefix Q4_PAGED=1 Q4_QSA=1 Q4_AUDIT=1
WHOLE := build/prefix-paged-fixture-2-qsa-audit/mock
INDEXED := build/regions-prefix-fixture-qsa-audit/mock
TRIAL := PYTHONPATH=../bindings/python python3 -B ../tests/qsa_switch.py --mock --audit

test-qsa-audit:
	$(MAKE) $(QSA_MOCK) $(WHOLE)
	$(MAKE) -f regions.mk $(QSA_MOCK) $(INDEXED)
	$(TRIAL) $(WHOLE) cold > build/qsa-cold.json
	$(TRIAL) $(WHOLE) full --control build/qsa-cold.json > build/qsa-full.json
	$(TRIAL) $(INDEXED) regions --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-regions.json
	$(TRIAL) $(INDEXED) policy --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-policy.json
	$(TRIAL) $(INDEXED) regions --cancel --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-cancel.json

.PHONY: test-plan test-prefix-regions
test-prefix-regions:
	$(MAKE) -f regions.mk Q4_PROFILE=prefix Q4_QSA=1 FIXTURE=1 test-regions all
	cd .. && PYTHONPATH=bindings/python python3 -B tests/test_q4_prices.py -v

test-plan: | $(OUT)
	$(CC) -I.. -std=c11 -O2 -Wall -Wextra -Werror ../tests/test_q4_region_plan.c -o build/test-q4-plan
	build/test-q4-plan

ifeq ($(FIXTURE)$(STATUS_SUFFIX),1)
$(OUT)/probe: $(MOCK) ../tests/q4_region_probe.c ../paged/platform.h
	$(CC) $(REGION_FLAGS) -c ../tests/q4_region_probe.c -o $@.o
	$(LD) -static -nostdlib -z noexecstack --wrap=cc_capture_regions -o $@ \
		$(MOCK).o $@.o $(ADAPTER) $(PAGED)

.PHONY: test-regions
test-regions: test-plan test $(OUT)/probe
ifeq ($(Q4_PROFILE),prefix)
	$(MAKE) FIXTURE=1 Q4_PAGED=1 build/prefix-paged-fixture-2-qsa/mock
	cd .. && PYTHONPATH=bindings/python python3 -B tests/test_q4_region_prefix.py -v
else
	$(MAKE) FIXTURE=1 Q4_PAGED=1 build/paged-fixture/mock
	cd .. && PYTHONPATH=bindings/python python3 -B tests/test_q4_regions.py -v
endif
endif
