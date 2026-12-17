// Exercise real sequence memory that has the right end position but is
// missing the first key/value pair. The outer record remains valid.
#include "checkpoint.hpp"
#include "llama-cpp.h"
#include <cassert>
#include <vector>

static void check(const char *path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    assert(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_threads = cp.n_threads_batch = 1;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    auto *c = ctx.get();
    assert(context_asm::supported(c));
    llama_set_causal_attn(c, false);
    assert(!context_asm::supported(c));
    llama_set_causal_attn(c, true);
    if (llama_model_is_recurrent(model.get()) || llama_model_is_hybrid(model.get()) ||
        llama_model_n_swa(model.get()) > 0) return;

    const uint32_t ids[] = {1, 2, 3, 4};
    llama_batch_ext_ptr batch(llama_batch_ext_init(c));
    for (int i = 0; i < 3; ++i) {
        assert(llama_batch_ext_add_token(batch.get(), 0, ids[i]) == i);
        assert(llama_batch_ext_set_pos(batch.get(), i, &i));
    }
    assert(llama_batch_ext_set_output_logits(batch.get(), 2, true));
    assert(!llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()));
    const uint8_t domain[32] = {};
    auto *cache = cc_create(1, 128u << 20, domain);
    assert(cache && context_asm::capture(c, cache, ids, 3));

    auto memory = llama_get_memory(c);
    assert(llama_memory_seq_rm(memory, 0, 0, 1));
    assert(llama_memory_seq_pos_min(memory, 0) == 1 && llama_memory_seq_pos_max(memory, 0) == 2);
    assert(!context_asm::capture(c, cache, ids, 3));
    std::vector<uint8_t> incomplete(llama_state_seq_get_size(c, 0));
    assert(llama_state_seq_get_data(c, incomplete.data(), incomplete.size(), 0) == incomplete.size());
    assert(cc_put(cache, ids, 3, incomplete.data(), incomplete.size()));
    const auto hit = context_asm::restore(c, cache, ids, 4);
    assert(hit.from == context_asm::source::rejected && !hit.tokens);
    assert(llama_memory_seq_pos_max(memory, 0) == -1);
    assert(!cc_destroy(cache));
}

int main(int argc, char **argv) {
    assert(argc == 2);
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();
    check(argv[1]);
    llama_backend_free();
}
