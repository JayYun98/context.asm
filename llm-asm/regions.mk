# make -C llm-asm -f regions.mk [FIXTURE=1] all
override Q4_PAGED := 1
STREAM := $(if $(filter 1,$(Q4_STREAM)),-stream)
DIRECT := $(if $(filter 1,$(Q4_DIRECT)),-direct)
OVERLAP := $(if $(filter 1,$(Q4_OVERLAP)),-overlap)
ifneq ($(origin Q4_OVERLAP_MIN),undefined)
ifneq ($(Q4_OVERLAP),1)
$(error Q4_OVERLAP_MIN requires Q4_OVERLAP=1)
endif
ifneq ($(shell python3 -c 'import re, sys; n = sys.argv[1]; \
	print(re.fullmatch("[1-9][0-9]{0,9}", n) and int(n) <= 2147483647)' \
	'$(subst ','"'"',$(value Q4_OVERLAP_MIN))'),True)
$(error Q4_OVERLAP_MIN must be a decimal integer in 1..2147483647 without leading zeros)
endif
override OVERLAP := -overlap-min$(Q4_OVERLAP_MIN)
endif
AUDIT := $(if $(filter 1,$(Q4_AUDIT)),-audit)
STAGING := $(STREAM)$(DIRECT)$(if $(DIRECT),$(AUDIT))
REGION_MODE := $(if $(filter prefix,$(Q4_PROFILE)),-prefix)$(if $(filter 1,$(FIXTURE)),-fixture)
override OUT := build/regions$(REGION_MODE)$(if $(filter 1,$(Q4_SAVE_STATUS)),-status)$(if $(filter 1,$(Q4_QSA)),-qsa)$(if $(filter 1,$(Q4_PARTIAL)),-partial)$(STREAM)$(DIRECT)$(OVERLAP)$(AUDIT)
override CORE := $(abspath build/q4-regions$(if $(filter prefix,$(Q4_PROFILE)),-prefix)$(STAGING).o)
include Makefile
FLAGS += -DQ4_REGIONS
ifeq ($(Q4_PARTIAL),1)
ifneq ($(Q4_PROFILE):$(Q4_QSA),prefix:1)
$(error Q4_PARTIAL requires Q4_PROFILE=prefix Q4_QSA=1)
endif
FLAGS += -DQ4_PARTIAL
endif

REGION_FLAGS := -D_GNU_SOURCE -I.. -std=c11 -O3 -Wall -Wextra -Werror -ffreestanding -fno-stack-protector -fno-builtin
PAGED := ../build/libcontext-paged.a
ifeq ($(Q4_STREAM),1)
ifneq ($(Q4_PARTIAL),1)
$(error Q4_STREAM requires Q4_PARTIAL=1)
endif
endif

ifeq ($(Q4_DIRECT),1)
ifneq ($(Q4_PARTIAL),1)
$(error Q4_DIRECT requires Q4_PARTIAL=1)
endif
ifeq ($(Q4_STREAM),1)
$(error Q4_DIRECT is incompatible with Q4_STREAM=1)
endif
ADAPTER_FLAGS := -DQ4_DIRECT $(if $(AUDIT),-DQ4_AUDIT)
FLAGS += -DQ4_DIRECT
endif

ifeq ($(Q4_OVERLAP),1)
ifneq ($(Q4_DIRECT),1)
$(error Q4_OVERLAP requires Q4_DIRECT=1)
endif
FLAGS += -DQ4_OVERLAP $(if $(Q4_OVERLAP_MIN),-DQ4_OVERLAP_MIN=$(Q4_OVERLAP_MIN))
endif

build/q4-adapter$(STAGING).o: q4_regions.c ../paged.h ../context.h | $(OUT)
	$(CC) $(REGION_FLAGS) $(ADAPTER_FLAGS) $(if $(STREAM),-DQ4_STREAM) -c $< -o $@

build/q4-policy.o: q4_policy.c ../paged.h ../context.h | $(OUT)
	$(CC) $(REGION_FLAGS) -c $< -o $@

ADAPTER := build/q4-adapter$(STAGING).o
ifeq ($(Q4_PROFILE),prefix)
ADAPTER += build/q4-policy.o
endif

$(CORE): $(ADAPTER) $(PAGED)
	$(LD) -r -o $@ $(ADAPTER) --whole-archive $(PAGED) --no-whole-archive


.PHONY: test-qsa-audit
QSA_MOCK := FIXTURE=1 Q4_PROFILE=prefix Q4_PAGED=1 Q4_QSA=1 Q4_AUDIT=1
WHOLE := build/prefix-paged-fixture-2-qsa-audit/mock
INDEXED := build/regions-prefix-fixture-qsa-audit/mock
PARTIAL := build/regions-prefix-fixture-qsa-partial$(DIRECT)$(OVERLAP)-audit/mock
TRIAL := PYTHONPATH=../bindings/python python3 -B ../tests/qsa_switch.py --mock --audit

ifdef Q4_OVERLAP_MIN
test-qsa-audit: MAKEOVERRIDES := $(filter-out Q4_OVERLAP_MIN=% Q4_OVERLAP_MIN:=%,$(MAKEOVERRIDES))
endif
test-qsa-audit: | $(OUT)
	$(CC) -I.. -std=c11 -O2 -Wall -Wextra -Werror -DQ4_STREAM ../tests/test_q4_region_plan.c -o build/test-q4-stream
	build/test-q4-stream
	$(MAKE) $(QSA_MOCK) $(WHOLE)
	env -u Q4_OVERLAP_MIN $(MAKE) -f regions.mk $(QSA_MOCK) Q4_PARTIAL=0 Q4_STREAM=0 Q4_DIRECT=0 Q4_OVERLAP=0 $(INDEXED)
	$(TRIAL) $(WHOLE) cold > build/qsa-cold.json
	$(TRIAL) $(WHOLE) full --control build/qsa-cold.json > build/qsa-full.json
	$(TRIAL) $(INDEXED) regions --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-regions.json
	$(TRIAL) $(INDEXED) policy --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-policy.json
	$(TRIAL) $(INDEXED) regions --cancel --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-cancel.json
	$(MAKE) -f regions.mk $(QSA_MOCK) Q4_PARTIAL=1 Q4_STREAM=0 $(PARTIAL)
	$(TRIAL) $(PARTIAL) regions --partial --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-partial.json
	$(TRIAL) $(PARTIAL) policy --partial --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-partial-policy.json
	$(TRIAL) $(PARTIAL) regions --partial --cancel --control build/qsa-cold.json --whole build/qsa-full.json > build/qsa-partial-cancel.json
ifeq ($(Q4_OVERLAP),1)
	python3 -B ../tests/test_q4_overlap.py $(PARTIAL) $(Q4_OVERLAP_MIN)
endif

.PHONY: test-direct-stage
STAGE_CC := $(CC) -I.. -D_GNU_SOURCE -std=c11 -O2 -Wall -Wextra -Werror -DQ4_DIRECT
test-direct-stage: $(PAGED) | $(OUT)
	$(STAGE_CC) ../tests/test_direct_stage.c $(PAGED) -o build/test-direct-stage
	build/test-direct-stage
	$(STAGE_CC) -DQ4_AUDIT ../tests/test_direct_stage.c $(PAGED) -o build/test-direct-stage-audit
	build/test-direct-stage-audit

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
