#include "checkpoint.hpp"

namespace context_asm {

bool supported(llama_context *ctx) {
    if (!ctx || !llama_get_memory(ctx) || llama_n_seq_max(ctx) != 1 ||
        !llama_get_causal_attn(ctx)) return false;
    const auto *model = llama_get_model(ctx);
    return llama_model_has_decoder(model) && !llama_model_has_encoder(model) &&
           !llama_model_is_diffusion(model);
}

bool at_boundary(llama_context *ctx, uint64_t count) {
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

} // namespace context_asm
