#include "checkpoint.hpp"
#include "paged.h"
#include <cstring>

namespace context_asm {

bool supported(llama_context *ctx) {
    if (!ctx || !llama_get_memory(ctx) || llama_n_seq_max(ctx) != 1 ||
        !llama_get_causal_attn(ctx)) return false;
    const auto *model = llama_get_model(ctx);
    return llama_model_has_decoder(model) && !llama_model_has_encoder(model) &&
           !llama_model_is_diffusion(model);
}

static bool at_boundary(llama_context *ctx, uint64_t count) {
    const auto mem = llama_get_memory(ctx);
    if (!count || count > llama_n_ctx_seq(ctx) ||
        llama_memory_seq_pos_max(mem, 0) != llama_pos(count - 1)) return false;

    const auto *model = llama_get_model(ctx);
    const auto first = llama_memory_seq_pos_min(mem, 0);
    if (first < 0) return false;
    // Recurrent memory may keep only the last position. For ordinary KV
    // both endpoints must cover the full prefix or the active SWA window.
    if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) return true;
    const int window = llama_model_n_swa(model);
    return first == 0 || (window > 0 && first <= llama_pos(count) - window);
}

static source hit_source(cc_cache *cache) {
    switch (cc_tier(cache)) {
        case CC_FILE: return source::file;
        case CC_RAM: return source::ram;
        case CC_DEVICE: return source::device;
        case CC_MIXED: return source::mixed;
        default: return source::rejected;
    }
}

resume restore(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count) {
    if (!supported(ctx)) return {source::rejected, 0, 0};
    auto memory = llama_get_memory(ctx);
    llama_memory_clear(memory, true);
    if (!cache || count < 2 || count > llama_n_ctx_seq(ctx)) return {source::cold, 0, 0};

    const void *state = nullptr;
    const auto hit = cc_borrow(cache, ids, count - 1, &state);
    if (!hit.tokens) return {source::cold, 0, 0};
    const auto from = hit_source(cache);
    if (from == source::rejected) return {from, 0, 0};
    const auto used = llama_state_seq_set_data(ctx, static_cast<const uint8_t *>(state),
                                               hit.bytes, 0);
    if (used == hit.bytes && at_boundary(ctx, hit.tokens)) return {from, hit.tokens, used};

    // Deserialization may have partially changed sequence 0.
    llama_memory_clear(memory, true);
    return {source::rejected, 0, 0};
}

static uint64_t serialize(void *user, void *dst, uint64_t bytes) noexcept {
    try {
        return llama_state_seq_get_data(static_cast<llama_context *>(user),
                                        static_cast<uint8_t *>(dst), bytes, 0);
    } catch (...) {
        return 0; // never unwind through the NASM callback frame
    }
}

uint64_t capture(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count) {
    if (!cache || !supported(ctx) || !at_boundary(ctx, count)) return 0;
    const auto size = llama_state_seq_get_size(ctx, 0);
    return cc_capture(cache, ids, count, ctx, size, serialize) ? size : 0;
}

// Layout is local to this adapter's domain, not a new core envelope.
// Save the model's distribution before sampling, never a generated token.
struct prompt_header {
    char magic[8];
    uint64_t count, vocab, state_bytes;
};
static_assert(sizeof(prompt_header) == 32 && sizeof(float) == 4);
static uint64_t vocab_size(llama_context *ctx) {
    return llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
}

struct prompt_writer {
    llama_context *ctx;
    prompt_header header;
    const float *scores;
};

static uint64_t serialize_prompt(void *user, void *dst, uint64_t bytes) noexcept {
    auto &item = *static_cast<prompt_writer *>(user);
    auto *out = static_cast<uint8_t *>(dst);
    const auto &h = item.header;
    const size_t logits = h.vocab * sizeof(float);
    if (bytes != sizeof(h) + logits + h.state_bytes) return 0;
    std::memcpy(out, &h, sizeof(h));
    std::memcpy(out + sizeof(h), item.scores, logits);
    return serialize(item.ctx, out + sizeof(h) + logits, h.state_bytes) == h.state_bytes ? bytes : 0;
}

uint64_t capture_prompt(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count) {
    if (!cache || !supported(ctx) || !at_boundary(ctx, count)) return 0;
    const auto size = llama_state_seq_get_size(ctx, 0);
    const auto vocab = vocab_size(ctx);
    const auto *scores = llama_get_logits_ith(ctx, -1);
    if (!scores || !size || size > CC_MAX_RECORD_BYTES) return 0;
    prompt_writer item{ctx, {{'C','T','X','L','O','G','0','1'}, count, vocab, size}, scores};
    const uint64_t n = sizeof(prompt_header) + vocab * sizeof(float) + size;
    return cc_capture(cache, ids, count, &item, n, serialize_prompt) ? n : 0;
}

resume restore_prompt(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count,
                      std::vector<float> &scores) {
    scores.clear();
    if (!supported(ctx)) return {source::rejected, 0, 0};
    auto mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    if (!cache || !count || count > llama_n_ctx_seq(ctx)) return {source::cold, 0, 0};

    const void *data = nullptr;
    const auto hit = cc_borrow_exact(cache, ids, count, &data);
    if (!hit.tokens) return {source::cold, 0, 0};
    const auto from = hit_source(cache);
    const auto vocab = vocab_size(ctx);
    const size_t offset = sizeof(prompt_header) + vocab * sizeof(float);
    if (from == source::rejected || hit.bytes <= offset || hit.tokens != count)
        return {source::rejected, 0, 0};
    prompt_header h;
    std::memcpy(&h, data, sizeof(h));
    if (std::memcmp(h.magic, "CTXLOG01", 8) || h.count != count || h.vocab != vocab ||
        h.state_bytes != hit.bytes - offset) return {source::rejected, 0, 0};

    const auto *raw = static_cast<const uint8_t *>(data);
    scores.resize(vocab);
    std::memcpy(scores.data(), raw + sizeof(h), vocab * sizeof(float));
    const auto used = llama_state_seq_set_data(ctx, raw + offset, h.state_bytes, 0);
    if (used == h.state_bytes && at_boundary(ctx, count)) return {from, count, hit.bytes};
    scores.clear();
    llama_memory_clear(mem, true);
    return {source::rejected, 0, 0};
}

} // namespace context_asm
