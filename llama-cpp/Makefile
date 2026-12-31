# Optional Linux x86-64 CPU consumer. No llama.cpp dependency in the core.
LLAMA_SRC ?= ../build/llama
LLAMA_BUILD ?= ../build/llama-cpu
BIN := $(abspath $(LLAMA_BUILD))/bin
JOBS ?= 4
OUT := ../build/ctx-llama
RUNTIME ?= ../build/ctx-runtime
INCLUDES := -I.. -I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/vendor
LIBS := $(addprefix $(BIN)/lib,llama.so ggml.so ggml-base.so ggml-cpu.so)
LINK := ../build/libcontext-paged.a -L$(BIN) -Wl,-rpath,$(BIN) -lllama -lggml-base

.PHONY: all engine test test-hybrid runtime
all: engine
	$(MAKE) $(OUT)

engine:
	cmake -S "$(LLAMA_SRC)" -B "$(LLAMA_BUILD)" -G Ninja \
		-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF \
		-DGGML_OPENMP=OFF -DGGML_CUDA=OFF -DLLAMA_BUILD_COMMON=OFF \
		-DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
		-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF
	cmake --build "$(LLAMA_BUILD)" --target llama -j $(JOBS)
	$(MAKE) -C .. paged build/ctx-peer

$(OUT): Makefile main.cpp engine.cpp boundary.cpp session.cpp session.hpp checkpoint.cpp checkpoint.hpp cuts.hpp driver.cpp driver.hpp ../context.h ../paged.h ../build/libcontext-paged.a $(LIBS) $(LLAMA_SRC)/vendor/hash/sha256/sha256.c
	$(CC) -O2 -I$(LLAMA_SRC)/vendor/hash -c $(LLAMA_SRC)/vendor/hash/sha256/sha256.c -o ../build/sha256.o
	$(CXX) -std=c++17 -Wall -Wextra -O2 $(INCLUDES) \
		-DENGINE_HASH='"$(shell sha256sum $(LIBS) | cut -c1-64 | sha256sum | cut -c1-64)"' \
		main.cpp engine.cpp boundary.cpp checkpoint.cpp driver.cpp session.cpp ../build/sha256.o $(LINK) -o $@

# Package a previously built driver with the exact libraries in ENGINE_HASH.
# Never overwrite a runtime that another process may still be using.
runtime: $(OUT) ../LICENSE $(LLAMA_SRC)/LICENSE run-container $(addsuffix .1,$(LIBS))
	$(MAKE) -C .. build/libcontext-paged.so.1
	mkdir "$(RUNTIME)"
	install -m 755 $(OUT) $(addsuffix .1,$(LIBS)) ../build/libcontext-paged.so.1 run-container "$(RUNTIME)/"
	install -m 644 ../LICENSE "$(RUNTIME)/LICENSE"
	install -m 644 "$(LLAMA_SRC)/LICENSE" "$(RUNTIME)/LICENSE.llama"
	install -d "$(RUNTIME)/tools" "$(RUNTIME)/bindings/python/context_asm"
	install -m 644 ../tools/ctx ../tools/ctx_*.py "$(RUNTIME)/tools/"
	install -m 644 ../bindings/python/context_asm/*.py "$(RUNTIME)/bindings/python/context_asm/"
	cd "$(RUNTIME)" && sha256sum ctx-llama lib*.so.1 LICENSE LICENSE.llama tools/* bindings/python/context_asm/*.py > SHA256SUMS

test: all
	test -f "$(MODEL)"
	$(CXX) -std=c++17 -Wall -Wextra -O2 $(INCLUDES) test_boundary.cpp boundary.cpp checkpoint.cpp $(LINK) -o ../build/test-boundary
	../build/test-boundary "$(MODEL)"
	python3 -B test_restart.py "$(OUT)" "$(MODEL)"
	python3 -B test_paged_driver.py "$(OUT)" "$(MODEL)"

test-hybrid: all
	test -f "$(MODEL)"
	python3 -B test_hybrid.py "$(OUT)" "$(MODEL)"

include gpu.mk
