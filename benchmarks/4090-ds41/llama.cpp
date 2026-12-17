#include "ggml-cpp.h"
#include "llama-cpp.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

constexpr int context = 4096;
constexpr size_t MiB = 1ull << 20;
constexpr size_t GiB = 1024 * MiB;

static std::string cpu_experts(const char * first, size_t free_vram) {
    constexpr int shards = 7;
    std::vector<char> prefix(std::strlen(first) + 1), path(prefix.size());
    if (!llama_split_prefix(prefix.data(), prefix.size(), first, 0, shards)) {
        throw std::runtime_error("expected the original *-00001-of-00007.gguf");
    }

    const std::string suffix = R"(\.ffn_(gate|up|down)_exps\.weight$)";
    const std::regex expert(R"(^blk\.([0-9]+))" + suffix);
    std::map<int, size_t> layers;
    size_t dense = 0, engram = 0;
    for (int i = 0; i < shards; ++i) {
        llama_split_path(path.data(), path.size(), prefix.data(), i, shards);
        gguf_context_ptr gguf(gguf_init_from_file(path.data(), {true, nullptr}));
        if (!gguf) {
            throw std::runtime_error(std::string("cannot read GGUF header: ") + path.data());
        }
        for (int64_t j = 0; j < gguf_get_n_tensors(gguf.get()); ++j) {
            const char * name = gguf_get_tensor_name(gguf.get(), j);
            size_t bytes = gguf_get_tensor_size(gguf.get(), j);
            std::cmatch match;
            if (std::regex_match(name, match, expert)) {
                layers[std::stoi(match[1])] += bytes;
            } else if (std::strcmp(name, "per_layer_token_embd.weight") == 0) {
                engram = bytes;
                std::fprintf(stderr, "Engram shard=%d type=%s lazy=%zu MiB\n", i + 1,
                             ggml_type_name(gguf_get_tensor_type(gguf.get(), j)), bytes / MiB);
            } else if (std::strcmp(name, "token_embd.weight") != 0) {
                dense += bytes;
            }
        }
    }
    if (!engram || layers.empty()) {
        throw std::runtime_error("missing Engram table or routed expert weights");
    }

    constexpr size_t reserve = 2 * GiB;
    if (free_vram < dense + reserve) {
        throw std::runtime_error("insufficient free VRAM for dense weights and context");
    }
    const size_t budget = std::min(14 * GiB, free_vram - dense - reserve);
    size_t best = 0;
    int lo = -1, hi = -1;
    for (auto start = layers.begin(); start != layers.end(); ++start) {
        size_t sum = 0;
        for (auto it = start; it != layers.end(); ++it) {
            sum += it->second;
            if (sum > budget) break;
            if (sum > best) {
                lo = start->first;
                hi = it->first;
                best = sum;
            }
        }
    }
    std::string cpu;
    for (const auto & [layer, bytes] : layers) {
        if (layer < lo || layer > hi) {
            if (!cpu.empty()) cpu += '|';
            cpu += std::to_string(layer);
        }
    }
    std::fprintf(stderr, "GPU plan (MiB): free=%zu dense=%zu experts=%zu layers=%d..%d reserve=%zu\n",
                 free_vram / MiB, dense / MiB, best / MiB, lo, hi, reserve / MiB);
    return cpu.empty() ? "" : "^blk\\.(" + cpu + ")" + suffix;
}

struct Request {
    int count;
    std::vector<llama_token> ids;
};

static int integer(std::string_view s, const char * error) {
    int value;
    auto r = std::from_chars(s.data(), s.data() + s.size(), value);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size() || value < 0) {
        throw std::invalid_argument(error);
    }
    return value;
}

static Request parse(const std::string & line, int vocab) {
    std::istringstream in(line);
    std::string op, count, csv, extra;
    if (!(in >> op >> count >> csv) || op != "GEN" || in >> extra) {
        throw std::invalid_argument("expected GEN <positive count> <id,id,...>");
    }
    Request req{integer(count, "invalid generation count"), {}};
    if (req.count < 1 || req.count > context) {
        throw std::invalid_argument("generation count must be 1..4096");
    }
    std::string_view ids(csv);
    for (;;) {
        size_t comma = ids.find(',');
        int id = integer(ids.substr(0, comma), "invalid token id");
        if (id >= vocab) {
            throw std::invalid_argument("token id outside vocabulary");
        }
        req.ids.push_back(id);
        if (req.ids.size() + req.count - 1 > context) {
            throw std::invalid_argument("request exceeds 4096 positions");
        }
        if (comma == ids.npos) {
            return req;
        }
        ids.remove_prefix(comma + 1);
    }
}

static void generate(llama_context * ctx, llama_batch_ext * batch, int vocab, const Request & req) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_pos pos = 0;
    llama_token next = LLAMA_TOKEN_NULL;
    int64_t prefill_us = 0, decode_us = 0;
    for (int i = 0; i < req.count; ++i) {
        const int64_t start = llama_time_us();
        llama_batch_ext_clear(batch);
        const auto * tokens = i == 0 ? req.ids.data() : &next;
        const int n = i == 0 ? int(req.ids.size()) : 1;
        for (int j = 0; j < n; ++j, ++pos) {
            const int idx = llama_batch_ext_add_token(batch, 0, tokens[j]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                throw std::runtime_error("batch rejected position " + std::to_string(pos));
            }
        }
        if (!llama_batch_ext_set_output_logits(batch, n - 1, true)) {
            throw std::runtime_error("cannot request final logits");
        }
        int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            throw std::runtime_error("llama_process returned " + std::to_string(rc) +
                                     " at position " + std::to_string(pos - 1));
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            throw std::runtime_error("no logits");
        }
        const auto * best = std::max_element(logits, logits + vocab);
        if (!std::isfinite(*best)) {
            throw std::runtime_error("non-finite top logit");
        }
        next = llama_token(best - logits);
        (i == 0 ? prefill_us : decode_us) += llama_time_us() - start;
        std::printf("T %d\n", next);
        std::fflush(stdout);
    }
    std::printf("DONE %d %zu %.3f %.3f length 0 0 0 0 0\n",
                req.count, req.ids.size(), prefill_us / 1000.0, decode_us / 1000.0);
    std::fflush(stdout);
}

static void run(const char * first, int threads, size_t free_vram) {
    const std::string cpu = cpu_experts(first, free_vram);
    const llama_model_tensor_buft_override overrides[] = {
        {cpu.c_str(), ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}
    };
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.tensor_buft_overrides = cpu.empty() ? nullptr : overrides;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    std::fprintf(stderr, "model=%s threads=%d ctx=%d mmap=on lazy=on greedy=argmax\n",
                 first, threads, context);
    llama_model_ptr model(llama_model_load_from_file(first, mp));
    if (!model) throw std::runtime_error("failed to load GGUF shards");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = context;
    cp.n_ubatch = 256;
    cp.n_outputs_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.op_offload = false; // CUDA otherwise stages host expert matrices for large prompt batches.
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) throw std::runtime_error("failed to allocate llama context");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    if (!batch) throw std::runtime_error("failed to allocate llama batch");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

    std::puts("READY");
    std::fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line == "QUIT") return;
        try {
            generate(ctx.get(), batch.get(), vocab, parse(line, vocab));
        } catch (const std::invalid_argument & e) {
            std::fprintf(stderr, "llama-ds41: %s\n", e.what());
            std::printf("ERR %s\n", e.what());
            std::fflush(stdout);
        }
    }
    if (std::cin.bad()) throw std::runtime_error("stdin read failed");
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s first_shard threads\n", argv[0]);
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char * msg, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(msg, stderr);
    }, nullptr);
    llama_backend_init();
    try {
        int threads = integer(argv[2], "invalid threads");
        if (!threads || threads > GGML_MAX_N_THREADS) {
            throw std::invalid_argument("threads must be 1.." + std::to_string(GGML_MAX_N_THREADS));
        }
        if (!llama_supports_mmap()) throw std::runtime_error("Engram requires mmap");
        auto gpu = ggml_backend_dev_by_name("CUDA0");
        if (!gpu) throw std::runtime_error("CUDA0 unavailable");
        size_t free_vram, total;
        ggml_backend_dev_memory(gpu, &free_vram, &total);
        std::fprintf(stderr, "CUDA0: %s (%zu MiB)\n", ggml_backend_dev_description(gpu), total / MiB);
        run(argv[1], threads, free_vram);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "llama-ds41: %s\n", e.what());
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    return 0;
}
