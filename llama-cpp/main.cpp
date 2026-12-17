#include "checkpoint.hpp"
#include "llama-cpp.h"
#include <nlohmann/json.hpp>
extern "C" {
#include <hash/sha256/sha256.h>
}

#include <algorithm>
#include <array>
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using context_asm::source;
using json = nlohmann::json;
using ids = std::vector<uint32_t>;
using std::runtime_error;

// The reference driver fixes all execution options. Bump this recipe when
// changing them. The model bytes include its tokenizer. Use immutable files.
static std::array<uint8_t, 32> domain(const char *path, const char *scope) {
    static constexpr char profile[] =
        "ctx-llama/1;seq0;cpu;ctx512;batch512;threads1;kv=f16;greedy;" ENGINE_HASH;
    static_assert(sizeof(ENGINE_HASH) == 65);
    sha256_t hash;
    sha256_init(&hash);
    sha256_update(&hash, reinterpret_cast<const uint8_t *>(profile), sizeof profile);
    sha256_update(&hash, reinterpret_cast<const uint8_t *>(scope), std::strlen(scope) + 1);
    std::ifstream model(path, std::ios::binary);
    std::array<char, 65536> block;
    while (model.read(block.data(), block.size()) || model.gcount()) {
        sha256_update(&hash, reinterpret_cast<const uint8_t *>(block.data()), model.gcount());
    }
    if (!model.eof() || model.bad()) throw runtime_error("model hash failed");
    std::array<uint8_t, 32> result;
    sha256_final(&hash, result.data());
    return result;
}

struct store {
    int fd = -1;
    cc_cache *cache = nullptr;
    store() = default;
    store(const store &) = delete;
    store &operator=(const store &) = delete;
    ~store() {
        if (cache) cc_destroy(cache);
        if (fd >= 0) close(fd);
    }
    void open_dir(const char *dir, const char *model, const char *scope) {
        if (!std::strcmp(dir, "-")) return;
        if (mkdir(dir, 0700) && errno != EEXIST) throw runtime_error("cannot create cache directory");
        fd = open(dir, O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) throw runtime_error("cannot open cache directory");
        cache = cc_create(1, 128ull << 20, domain(model, scope).data());
        if (!cache || !cc_bind(cache, fd, 8)) throw runtime_error("cannot create cache");
    }
};

static ids tokenize(const llama_vocab *vocab, const std::string &prompt, int limit) {
    if (prompt.size() > 65536) throw runtime_error("input line too long");
    std::vector<llama_token> tokens(limit);
    const int n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), limit, true, false);
    if (n <= 0) throw runtime_error("empty token stream or prompt exceeds context");
    return ids(tokens.begin(), tokens.begin() + n);
}

static std::string text(const llama_vocab *vocab, const std::vector<llama_token> &tokens) {
    // This is a continuation, so the first generated space is significant.
    std::string result;
    std::vector<char> piece(128);
    for (auto token : tokens) {
        int n = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
        if (n < 0 && n != INT32_MIN) {
            piece.resize(-n);
            n = llama_token_to_piece(vocab, token, piece.data(), piece.size(), 0, false);
        }
        if (n < 0) throw runtime_error("detokenization failed");
        result.append(piece.data(), n);
    }
    return result;
}

static void process(llama_context *ctx, llama_batch_ext *batch, const uint32_t *tokens,
                    int start, int count, bool logits) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const llama_pos pos = start + i;
        int j = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (j < 0 || !llama_batch_ext_set_pos(batch, j, &pos)) throw runtime_error("invalid batch");
    }
    if (logits && !llama_batch_ext_set_output_logits(batch, count - 1, true))
        throw runtime_error("cannot request logits");
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) throw runtime_error("decode failed");
}

static json run(llama_context *ctx, llama_batch_ext *batch, cc_cache *cache,
                const llama_vocab *vocab, const std::string &prompt, int steps) {
    const ids input = tokenize(vocab, prompt, int(llama_n_ctx_seq(ctx)) - steps + 1);
    const int n = int(input.size());
    const int64_t begin = llama_time_us();
    const auto hit = context_asm::restore(ctx, cache, input.data(), n);
    const int64_t lookup = llama_time_us() - begin;
    uint64_t saved = 0;
    int64_t disk = 0;
    if (!cache) {
        process(ctx, batch, input.data(), 0, n, true); // independent unsplit baseline
    } else {
        const int prefix = n - 1;
        if (int(hit.tokens) < prefix) {
            process(ctx, batch, input.data() + hit.tokens, hit.tokens, prefix - hit.tokens, false);
            saved = context_asm::capture(ctx, cache, input.data(), prefix);
            if (saved) disk = cc_status(cache);
        }
        process(ctx, batch, &input.back(), prefix, 1, true);
    }

    std::vector<llama_token> generated;
    int64_t first = 0;
    for (int i = 0; i < steps; ++i) {
        const auto *logits = llama_get_logits_ith(ctx, -1);
        if (!logits) throw runtime_error("no logits");
        const auto *best = std::max_element(logits, logits + llama_vocab_n_tokens(vocab));
        if (!std::isfinite(*best)) throw runtime_error("invalid logits");
        const uint32_t token = best - logits;
        generated.push_back(token);
        if (!i) first = llama_time_us() - begin;
        if (i + 1 < steps) process(ctx, batch, &token, n + i, 1, true);
    }
    const char *tier = !cache ? "off" : hit.from == source::file ? "file" :
                       hit.from == source::ram ? "ram" : hit.from == source::rejected ? "rejected" : "cold";
    return {{"source", tier}, {"prompt_tokens", n}, {"reused", hit.tokens},
            {"prefill_tokens", n - hit.tokens}, {"restored_bytes", hit.bytes},
            {"saved_bytes", saved}, {"disk_status", disk}, {"lookup_us", lookup},
            {"ttft_us", first}, {"ids", generated}, {"text", text(vocab, generated)}};
}

static void generate(int argc, char **argv) {
    for (const char *flag : {"LLAMA_MOE_RANDOM_ROUTING", "LLAMA_MOE_AMAX_SKIP",
                             "LLAMA_KV_ROWS_DISABLE", "LLAMA_ATTN_ROT_DISABLE"}) {
        if (std::getenv(flag)) throw runtime_error(std::string("unset ") + flag + " for the fixed CPU profile");
    }
    int steps = 32;
    if (argc >= 4) {
        const auto end = argv[3] + std::strlen(argv[3]);
        const auto parsed = std::from_chars(argv[3], end, steps);
        if (parsed.ec != std::errc{} || parsed.ptr != end || steps < 1 || steps > 256)
            throw runtime_error("tokens must be in 1..256");
    }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) throw runtime_error("failed to load GGUF");
    char shards[16];
    if (llama_model_meta_val_str(model.get(), "split.count", shards, sizeof shards) >= 0 &&
        std::strcmp(shards, "1")) throw runtime_error("use a single-file model");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.n_outputs_max = 1;
    cp.offload_kqv = cp.op_offload = false;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!context_asm::supported(ctx.get())) throw runtime_error("expected a single causal decoder sequence");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    if (!batch) throw runtime_error("batch allocation failed");
    store storage;
    storage.open_dir(argv[2], argv[1], argc == 5 ? argv[4] : "default");
    std::string prompt;
    while (std::getline(std::cin, prompt)) {
        auto result = run(ctx.get(), batch.get(), storage.cache, llama_model_get_vocab(model.get()),
                          prompt, steps);
        std::cout << result.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        std::cerr << "usage: ctx-llama MODEL.gguf CACHE_DIR|- [TOKENS] [NAMESPACE]\n"
                     "One text prompt per line. Use - to disable caching.\n";
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char *msg, void *) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(msg, stderr);
    }, nullptr);
    llama_backend_init();
    int rc = 0;
    try {
        generate(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "ctx-llama: " << e.what() << '\n';
        rc = 1;
    }
    llama_backend_free();
    return rc;
}
