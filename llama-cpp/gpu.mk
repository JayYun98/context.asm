# Link a session-only worker against an existing GPU build (Linux or macOS).
GPU_PREFIX ?= $(LLAMA_SRC)
GPU_GGML ?= $(GPU_PREFIX)
GPU_LIB ?= $(BIN)
GPU_GGML_LIB ?= $(GPU_LIB)
GPU_EXT ?= so
GPU_LIBS = $(GPU_LIB)/libllama.$(GPU_EXT) $(GPU_GGML_LIB)/libggml.$(GPU_EXT) $(GPU_GGML_LIB)/libggml-base.$(GPU_EXT)
GPU_BACKENDS ?= $(wildcard $(addprefix $(GPU_GGML_LIB)/libggml-,$(addsuffix .$(GPU_EXT),cpu cuda metal)))
# Linux must also locate transitive backends loaded by libggml.
ifeq ($(shell uname -s),Linux)
GPU_LINK_BACKENDS = -Wl,--no-as-needed $(GPU_BACKENDS) -Wl,--as-needed
endif
GPU_SOURCES = gpu.cpp engine.cpp session.cpp boundary.cpp

.PHONY: gpu-worker
gpu-worker: $(GPU_LIBS) $(GPU_BACKENDS) $(GPU_SOURCES)
	mkdir -p ../build
	$(CC) -O2 -I$(LLAMA_SRC)/vendor/hash -c $(LLAMA_SRC)/vendor/hash/sha256/sha256.c -o ../build/gpu-sha256.o
	$(CXX) -std=c++17 -DCTX_GPU_WORKER -O2 -Wall -Wextra -I.. -I$(GPU_PREFIX)/include -I$(GPU_GGML)/include \
		-I$(LLAMA_SRC)/ggml/include -I$(LLAMA_SRC)/vendor \
		-DENGINE_HASH='"$(shell python3 -c "import sys,hashlib; print(hashlib.sha256(b''.join(hashlib.sha256(open(p,'rb').read()).digest() for p in sys.argv[1:])).hexdigest())" $(GPU_LIBS) $(GPU_BACKENDS) $(GPU_SOURCES))"' \
		$(GPU_SOURCES) ../build/gpu-sha256.o $(GPU_LIBS) \
		$(GPU_LINK_BACKENDS) -Wl,-rpath,$(GPU_LIB) -Wl,-rpath,$(GPU_GGML_LIB) -o ../build/ctx-llama-gpu
