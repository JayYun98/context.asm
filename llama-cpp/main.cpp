#include "checkpoint.hpp"
#include "driver.hpp"
#include "session.hpp"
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
std::array<uint8_t, 32> domain(const char *path, const char *scope,
                                     const std::string &boundary) {
    static constexpr char profile[] =
        "ctx-llama/1;seq0;cpu;ctx512;batch512;threads1;kv=f16;greedy;" ENGINE_HASH;
    static_assert(sizeof(ENGINE_HASH) == 65);
    sha256_t hash;
    sha256_init(&hash);
    sha256_update(&hash, reinterpret_cast<const uint8_t *>(profile), sizeof profile);
    const auto *s = reinterpret_cast<const uint8_t *>(boundary.c_str());
    sha256_update(&hash, s, boundary.size() + 1);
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

ids tokenize(const llama_vocab *vocab, const std::string &prompt, int limit) {
    if (prompt.size() > 65536) throw runtime_error("input line too long");
    std::vector<llama_token> tokens(limit);
    const int n = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), limit, true, false);
    if (n <= 0) throw runtime_error("empty token stream or prompt exceeds context");
    return ids(tokens.begin(), tokens.begin() + n);
}

std::string text(const llama_vocab *vocab, const std::vector<llama_token> &tokens) {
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

void process(llama_context *ctx, llama_batch_ext *batch, const uint32_t *tokens,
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

static json run(llama_context *ctx, llama_batch_ext *batch, store &storage,
                const llama_vocab *vocab, const ids &input, const ids &next) {
    cc_cache *cache = storage.cache;
    const int steps = storage.args.steps;
    const int n = int(input.size());
    const int target = int(storage.target(n));
    const bool exact = storage.args.boundary == "prompt";
    std::vector<float> scores;
    const int64_t begin = llama_time_us();
    const bool waiting = storage.pending;
    storage.poll(true);
    const int64_t prefetched = storage.prefetched;
    storage.prefetched = 0;
    const int64_t wait = waiting ? llama_time_us() - begin : 0;
    const auto hit = exact ? context_asm::restore_prompt(ctx, cache, input.data(), n, scores)
                           : context_asm::restore(ctx, cache, input.data(), target + 1);
    const int64_t lookup = llama_time_us() - begin;
    uint64_t saved = 0;
    int64_t disk = 0, capture_us = 0;
    if (!cache) {
        process(ctx, batch, input.data(), 0, n, true); // independent unsplit baseline
    } else if (exact) {
        if (!hit.tokens) {
            process(ctx, batch, input.data(), 0, n, true);
            const auto save_start = llama_time_us();
            saved = context_asm::capture_prompt(ctx, cache, input.data(), n);
            capture_us = llama_time_us() - save_start;
            disk = cc_status(cache);
        }
    } else {
        const int prefix = target;
        if (int(hit.tokens) < prefix) {
            process(ctx, batch, input.data() + hit.tokens, hit.tokens, prefix - hit.tokens, false);
            const auto save_start = llama_time_us();
            saved = context_asm::capture(ctx, cache, input.data(), prefix);
            capture_us = llama_time_us() - save_start;
            disk = cc_status(cache);
        }
        process(ctx, batch, input.data() + prefix, prefix, n - prefix, true);
    }

    const auto submit_start = llama_time_us();
    storage.submit(next.data(), next.size());
    const auto submit_us = !next.empty() ? llama_time_us() - submit_start : 0;
    std::vector<llama_token> generated;
    int64_t first = 0;
    for (int i = 0; i < steps; ++i) {
        const auto *logits = i == 0 && !scores.empty() ? scores.data() : llama_get_logits_ith(ctx, -1);
        if (!logits) throw runtime_error("no logits");
        const auto *best = std::max_element(logits, logits + llama_vocab_n_tokens(vocab));
        if (!std::isfinite(*best)) throw runtime_error("invalid logits");
        const uint32_t token = best - logits;
        generated.push_back(token);
        if (!i) first = llama_time_us() - begin;
        if (i + 1 < steps) process(ctx, batch, &token, n + i, 1, true);
        if (storage.pending && i + 1 < steps) storage.poll(false);
    }
    const int64_t generation = llama_time_us() - begin;
    const int64_t decode = generation - first;
    const char *tier = !cache ? "off" : hit.from == source::file ? "file" :
                       hit.from == source::mixed ? "mixed" : hit.from == source::device ? "device" :
                       hit.from == source::ram ? "ram" : hit.from == source::rejected ? "rejected" : "cold";
    return {{"source", tier}, {"boundary", storage.args.boundary}, {"target", target},
            {"prompt_tokens", n}, {"reused", hit.tokens},
            {"prefill_tokens", n - hit.tokens}, {"restored_bytes", hit.bytes},
            {"saved_bytes", saved}, {"disk_status", disk}, {"lookup_us", lookup},
            {"capture_us", capture_us}, {"prefetched", prefetched}, {"wait_us", wait},
            {"submit_us", submit_us}, {"steps", steps}, {"generation_us", generation},
            {"decode_us", decode}, {"decode_tps", steps > 1 && decode > 0 ?
                json((steps - 1) * 1e6 / decode) : json(nullptr)},
            {"ttft_us", first}, {"ids", generated}, {"text", text(vocab, generated)}};
}

static void generate(int argc, char **argv) {
    for (const char *flag : {"LLAMA_MOE_RANDOM_ROUTING", "LLAMA_MOE_AMAX_SKIP",
                             "LLAMA_KV_ROWS_DISABLE", "LLAMA_ATTN_ROT_DISABLE"}) {
        if (std::getenv(flag)) throw runtime_error(std::string("unset ") + flag + " for the fixed CPU profile");
    }
    if (argc == 3 && !std::strcmp(argv[1], "--session-engine")) return decode_session(argv[2]);
    settings config(argc, argv);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(argv[1], mp));
    if (!model) throw runtime_error("failed to load GGUF");
    char shards[16];
    if (llama_model_meta_val_str(model.get(), "split.count", shards, sizeof shards) >= 0 &&
        std::strcmp(shards, "1")) throw runtime_error("use a single-file model");

    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    if (config.boundary == "chunk32") cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.n_outputs_max = 1;
    cp.offload_kqv = cp.op_offload = false;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!context_asm::supported(ctx.get())) throw runtime_error("expected a single causal decoder sequence");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    if (!batch) throw runtime_error("batch allocation failed");
    store storage(config);
    if (std::strcmp(config.path, "-"))
        storage.open_dir(domain(config.model, config.scope, config.boundary));
    const auto *vocab = llama_model_get_vocab(model.get());
    const int limit = int(llama_n_ctx_seq(ctx.get())) - config.steps + 1;
    std::string prompt;
    ids queued;
    while (!queued.empty() || std::getline(std::cin, prompt)) {
        ids input;
        if (queued.empty()) input = tokenize(vocab, prompt, limit);
        else input.swap(queued);
        if (config.lookahead && std::getline(std::cin, prompt))
            queued = tokenize(vocab, prompt, limit);
        auto result = run(ctx.get(), batch.get(), storage, vocab, input, queued);
        storage.report(result);
        std::cout << result.dump(-1, ' ', false, json::error_handler_t::replace) << std::endl;
    }
}

int main(int argc, char **argv) {
    if (argc < 3 || !std::strcmp(argv[1], "--help")) {
        std::cerr << "usage: ctx-llama MODEL.gguf CACHE_DIR|- [TOKENS] [NAMESPACE]\n"
                     "          [--paged] [--ram-bytes N] [--storage-bytes N] [--page-bytes N]\n"
                     "          [--record-limit N] [--slots N] [--stats] [--lookahead] [--io auto|worker|ring]\n"
                     "          [--boundary auto|prompt|chunk32]\n"
                     "Named sessions: tools/ctx run MODEL --session NAME --prompt TEXT\n"
                     "One text prompt per line. Use - to disable caching. Lookahead needs a finite batch.\n";
        return argc == 2 && !std::strcmp(argv[1], "--help") ? 0 : 2;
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
