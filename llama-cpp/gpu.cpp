#include "session.hpp"
#include <cstring>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc != 3 || std::strcmp(argv[1], "--session-engine")) {
        std::cerr << "usage: ctx-llama-gpu --session-engine MODEL.gguf\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char *msg, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(msg, stderr);
    }, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    int status = 0;
    try {
        auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu) gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!gpu) throw std::runtime_error("no GPU backend available");
        decode_session(argv[2], gpu);
    } catch (const std::exception &e) {
        std::cerr << "ctx-llama-gpu: " << e.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
