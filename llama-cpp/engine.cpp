#include "session.hpp"
extern "C" {
#include <hash/sha256/sha256.h>
}
#include <cstring>
#include <fstream>
#include <stdexcept>

using ids = std::vector<uint32_t>;
using std::runtime_error;

// The reference driver fixes all execution options. Bump this recipe when
// changing them. The model bytes include its tokenizer. Use immutable files.
std::array<uint8_t, 32> domain(const char *path, const char *scope,
                               const std::string &boundary) {
    static constexpr char profile[] =
#ifdef CTX_GPU_WORKER
        "ctx-llama-gpu/1;seq0;offload=all;threads1;host-mt19937;" ENGINE_HASH;
#else
        "ctx-llama/1;seq0;cpu;ctx512;batch512;threads1;kv=f16;greedy;" ENGINE_HASH;
#endif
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
