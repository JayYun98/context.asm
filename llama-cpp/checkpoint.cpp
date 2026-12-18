#include "checkpoint.hpp"
#include "paged.h"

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

resume restore(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count) {
    if (!supported(ctx)) return {source::rejected, 0, 0};
    auto memory = llama_get_memory(ctx);
    llama_memory_clear(memory, true);
    if (!cache || count < 2 || count > llama_n_ctx_seq(ctx)) return {source::cold, 0, 0};

    const void *state = nullptr;
    const auto hit = cc_borrow(cache, ids, count - 1, &state);
    if (!hit.tokens) return {source::cold, 0, 0};
    source from;
    switch (cc_tier(cache)) {
        case CC_FILE: from = source::file; break;
        case CC_RAM: from = source::ram; break;
        case CC_DEVICE: from = source::device; break;
        case CC_MIXED: from = source::mixed; break;
        default: return {source::rejected, 0, 0};
    }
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

} // namespace context_asm
