#include "session.hpp"
#include "checkpoint.hpp"
#include "llama-cpp.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {
using json = nlohmann::json;
using std::runtime_error;
using ids = std::vector<uint32_t>;

std::string line() {
    std::string s;
    if (!std::getline(std::cin, s) || s.size() > (2 << 20)) throw runtime_error("invalid engine request");
    return s;
}

struct observation {
    ggml_backend_dev_t device;
    bool complete = false;

    static bool eval(ggml_tensor *t, bool ask, void *data) {
        auto &obs = *static_cast<observation *>(data);
        if (ask) {
            return !obs.complete && t->op == GGML_OP_MUL_MAT && t->buffer &&
                ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == obs.device;
        }
        obs.complete = true;
        return true;
    }
};

std::string identity(const char *path, const json &recipe, const std::string &device) {
    std::string hex;
    const std::string scope = device.empty() ? "named-decode/1" : "named-decode-gpu/1/" + device;
    for (uint8_t byte : domain(path, scope.c_str(), recipe.dump())) {
        static constexpr char digits[] = "0123456789abcdef";
        hex += digits[byte >> 4];
        hex += digits[byte & 15];
    }
    return hex;
}

struct sampler {
    const int vocab, top;
    const double temperature;
    std::mt19937 rng;
    llama_sampler_ptr grammar, penalty;
    std::vector<llama_token_data> candidates;

    sampler(const llama_vocab *v, const json &recipe)
        : vocab(llama_vocab_n_tokens(v)), top(recipe.at("top_k")),
          temperature(recipe.at("temperature")), rng(recipe.at("seed").get<uint32_t>()) {
        const float repeat = recipe.at("repeat");
        const auto rules = recipe.at("grammar").get<std::string>();
        if (temperature < 0 || temperature > 10 || top < 1 || top > vocab ||
            repeat < 0.01f || repeat > 100 || rules.size() > 65536 || rules.find('\0') != std::string::npos)
            throw runtime_error("invalid sampling settings");
        if (!rules.empty()) {
            grammar.reset(llama_sampler_init_grammar(v, rules.c_str(), "root"));
            if (!grammar) throw runtime_error("invalid GBNF grammar");
        }
        if (repeat != 1) {
            penalty.reset(llama_sampler_init_penalties(vocab, 64, repeat, 0, 0));
            if (!penalty) throw runtime_error("invalid repetition penalty");
        }
    }

    void accept(uint32_t token) {
        if (grammar) llama_sampler_accept(grammar.get(), token);
        if (penalty) llama_sampler_accept(penalty.get(), token);
    }

    void resume(const json &state, const ids &generated) {
        std::istringstream in(state.at("rng").get<std::string>());
        if (!(in >> rng) || in.peek() != EOF) throw runtime_error("invalid RNG state");
        for (auto token : generated) accept(token);
    }

    std::string save() const {
        std::ostringstream out;
        out << rng;
        return out.str();
    }

    uint32_t next(const float *scores) {
        if (!scores) throw runtime_error("missing next-token logits");
        if (!grammar && !penalty && !temperature) {
            auto best = std::max_element(scores, scores + vocab);
            if (!std::isfinite(*best)) throw runtime_error("no valid token");
            return best - scores;
        }
        candidates.resize(vocab);
        for (int i = 0; i < vocab; ++i) candidates[i] = {i, scores[i], 0};
        llama_token_data_array array{candidates.data(), candidates.size(), -1, false};
        if (penalty) llama_sampler_apply(penalty.get(), &array);
        if (grammar) llama_sampler_apply(grammar.get(), &array);
        auto first = array.data;
        auto last = first + array.size;
        auto valid = std::remove_if(first, last, [](auto x) { return !std::isfinite(x.logit); });
        if (valid == first) throw runtime_error("no valid token");
        last = first + std::min<ptrdiff_t>(valid - first, temperature ? top : 1);
        std::partial_sort(first, last, valid, [](auto x, auto y) {
            return x.logit == y.logit ? x.id < y.id : x.logit > y.logit;
        });
        if (!temperature) return first->id;
        double mass = 0;
        for (auto p = first; p != last; ++p) {
            p->p = std::exp((p->logit - first->logit) / temperature);
            mass += p->p;
        }
        double cutoff = std::generate_canonical<double, 53>(rng) * mass;
        for (auto p = first; p != last; ++p)
            if ((cutoff -= p->p) < 0) return p->id;
        return (last - 1)->id;
    }
};


void save(llama_context *ctx, const sampler &sample, const json &recipe, const std::string &profile,
          const ids &prompt, const ids &generated) {
    const auto start = llama_time_us();
    if (!context_asm::at_boundary(ctx, prompt.size() + generated.size() - 1))
        throw runtime_error("wrong save boundary");
    const auto size = llama_state_seq_get_size(ctx, 0);
    if (!size || size >= (256u << 20)) throw runtime_error("state exceeds session limit");
    std::vector<uint8_t> data(size);
    if (llama_state_seq_get_data(ctx, data.data(), size, 0) != size)
        throw runtime_error("incomplete checkpoint");
    const json meta{{"kind", "decode"}, {"profile", profile}, {"prompt", prompt},
                    {"generated", generated}, {"recipe", recipe}, {"rng", sample.save()}};
    const json header{{"state_bytes", size}, {"meta", meta},
                      {"serialize_us", llama_time_us() - start}};
    std::cout << header.dump() << '\n';
    std::cout.write(reinterpret_cast<const char *>(data.data()), size).flush();
    if (!std::cout) throw runtime_error("checkpoint pipe closed");
}

} // namespace


void decode_session(const char *path, ggml_backend_dev_t gpu) {
    const auto started = llama_time_us();
    const json req = json::parse(line());
    const json &recipe = req.at("recipe");
    const int limit = recipe.at("ctx"), steps = req.at("steps");
    if (limit < 64 || limit > 131072 || steps <= 0 || steps > limit)
        throw runtime_error("invalid context or number of steps");
    const bool restoring = req.contains("meta");
    std::string device;
    if (gpu) device = std::string(ggml_backend_dev_name(gpu)) + "/" + ggml_backend_dev_description(gpu);
    const auto profile = identity(path, recipe, device);
    if (restoring && (req.at("meta").at("profile") != profile || req.at("meta").at("recipe") != recipe))
        throw runtime_error("incompatible model, build or sampling profile");

    auto mp = llama_model_default_params();
    ggml_backend_dev_t devices[] = {gpu, nullptr};
    if (gpu) mp.devices = devices;
    mp.n_gpu_layers = gpu ? INT32_MAX : 0;
    llama_model_ptr model(llama_model_load_from_file(path, mp));
    if (!model) throw runtime_error("cannot load session model");
    char shards[16];
    if (llama_model_meta_val_str(model.get(), "split.count", shards, sizeof shards) >= 0 &&
        std::strcmp(shards, "1")) throw runtime_error("use a single-file model");

    auto cp = llama_context_default_params();
    cp.n_ctx = limit;
    cp.n_batch = cp.n_ubatch = std::min(512, limit);
    cp.n_threads = cp.n_threads_batch = 1;
    cp.n_outputs_max = 1;
    observation obs{gpu};
    cp.offload_kqv = cp.op_offload = gpu != nullptr;
    if (gpu) {
        cp.cb_eval = observation::eval;
        cp.cb_eval_user_data = &obs;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!context_asm::supported(ctx.get())) throw runtime_error("expected a single causal decoder");
    llama_batch_ext_ptr batch(llama_batch_ext_init(ctx.get()));
    if (!batch) throw runtime_error("cannot allocate batch");
    const auto *vocab = llama_model_get_vocab(model.get());
    sampler sample(vocab, recipe);
    ids prompt, generated;
    if (restoring) {
        const auto &m = req.at("meta");
        prompt = m.at("prompt").get<ids>();
        generated = m.at("generated").get<ids>();
        if (m.at("kind") != "decode" || generated.empty())
            throw runtime_error("not a decode checkpoint");
    } else {
        prompt = tokenize(vocab, req.at("prompt"), limit);
    }
    const auto bad = [&](uint32_t id) { return id >= uint32_t(sample.vocab); };
    if (prompt.empty() || prompt.size() + generated.size() + steps - 1 > size_t(limit) ||
        std::any_of(prompt.begin(), prompt.end(), bad) ||
        std::any_of(generated.begin(), generated.end(), bad))
        throw runtime_error("invalid token or context exhausted");

    const size_t old = generated.size();
    const auto begin = llama_time_us();
    obs.complete = false;
    int64_t restore_us = 0;
    if (restoring) {
        const auto size = req.at("state_bytes").get<size_t>();
        if (!size || size >= (256u << 20)) throw runtime_error("invalid state length");
        std::vector<uint8_t> bytes(size);
        if (!std::cin.read(reinterpret_cast<char *>(bytes.data()), size) ||
            llama_state_seq_set_data(ctx.get(), bytes.data(), size, 0) != size ||
            !context_asm::at_boundary(ctx.get(), prompt.size() + old - 1))
            throw runtime_error("invalid sequence checkpoint");
        sample.resume(req.at("meta"), generated);
        restore_us = llama_time_us() - begin;
    } else {
        for (size_t i = 0; i < prompt.size(); i += cp.n_batch) {
            const int n = std::min<size_t>(cp.n_batch, prompt.size() - i);
            process(ctx.get(), batch.get(), prompt.data() + i, i, n, i + n == prompt.size());
        }
    }


    // At every suspension the final emitted ID is pending. The next decode,
    // whether on this process or a new one, consumes it exactly once.
    for (int i = 0; i < steps; ++i) {
        if (!generated.empty())
            process(ctx.get(), batch.get(), &generated.back(), prompt.size() + generated.size() - 1, 1, true);
        const auto token = sample.next(llama_get_logits_ith(ctx.get(), -1));
        sample.accept(token);
        generated.push_back(token);
        const auto now = llama_time_us();
        json event{{"id", token}, {"elapsed_us", now - begin}};
        if (gpu) {
            if (!obs.complete) throw runtime_error("no completed GPU matrix product in decode");
            event["gpu"] = device;
            obs.complete = false;
        }
        const auto piece = text(vocab, {llama_token(token)});
        event["piece"] = std::vector<uint8_t>(piece.begin(), piece.end());
        if (!i) {
            event["load_us"] = begin - started;
            event["restored"] = restoring ? prompt.size() + old - 1 : 0;
            event["restore_us"] = restore_us;
            event["prompt_tokens"] = prompt.size();
        }
        std::cout << event.dump() << std::endl;
        const auto action = line();
        if (action == "finish") return;
        if (action == "snapshot" || action == "suspend") {
            save(ctx.get(), sample, recipe, profile, prompt, generated);
            if (action == "suspend") return;
        } else if (action != "next") {
            throw runtime_error("invalid session operation");
        }
    }
    throw runtime_error("expected stop at step limit");
}
