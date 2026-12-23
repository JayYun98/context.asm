#pragma once

#include "context.h"
#include "llama.h"
#include <vector>

// Single owner, decoder sequence 0, positions starting at zero.
// The caller supplies a cache domain bound to this engine and model.
namespace context_asm {

enum class source { cold, ram, file, device, mixed, rejected };

struct resume {
    source from;
    uint64_t tokens;
    uint64_t bytes;
};

// Require an exclusively owned, single-sequence causal decoder. Check this
// before splitting prefill; noncausal attention needs the entire prompt.
bool supported(llama_context *ctx);
bool at_boundary(llama_context *ctx, uint64_t count);

// Clears the entire context, then restores at most count - 1 prompt tokens.
// Process ids[result.tokens:count] to obtain fresh logits on every path.
// Set exact_cut after pricing a particular cut: reject a shorter fallback.
resume restore(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count,
               bool exact_cut = false);

// Call immediately after processing exactly ids[0:count]. Returns bytes
// admitted, or zero. Inspect cc_status separately for disk errors.
uint64_t capture(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count);

// Exact prompts have their own domain. Store the final unsampled logits
// together with the state so restoring never changes the prefill shape.
resume restore_prompt(llama_context *ctx, cc_cache *cache, const uint32_t *ids,
                      uint64_t count, std::vector<float> &scores);
uint64_t capture_prompt(llama_context *ctx, cc_cache *cache, const uint32_t *ids, uint64_t count);

} // namespace context_asm
