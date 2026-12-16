// Both executables use this exact token loop. Only the provider differs.
#include "pool.hpp"
#include "q4_engine.hpp"
#include "q4_kv_elastic.hpp"
#include "q4_tier.hpp"
#include "strata/kernels/ngram.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>

using namespace strata::q4lite;
using Clock = std::chrono::steady_clock;

static int number(std::string_view s, int low, int high) {
    int v;
    auto r = std::from_chars(s.data(), s.data()+s.size(), v);
    if (r.ec != std::errc{} || r.ptr != s.data()+s.size() || v < low || v > high)
        throw std::runtime_error("invalid integer: " + std::string(s));
    return v;
}

static void require(bool ok, const std::string& err) {
    if (!ok) throw std::runtime_error(err);
}

int main(int argc, char** argv) try {
    EngineOptions opt;
    opt.logits_rows = 16;  // match q4_main's greedy generation buffer
    std::string path, ple_path, prompts, err;
    int gen = 100, reserve = 1536;
    for (int i = 1; i < argc; i += 2) {
        std::string key = argv[i];
        require(i+1 < argc, "missing value: " + key);
        std::string val = argv[i+1];
        if (key == "--model") path = val;
        else if (key == "--ple-gguf") ple_path = val;
        else if (key == "--prompts") prompts = val;
        else if (key == "--gen") gen = number(val, 2, 32768);
        else if (key == "--max-ctx") opt.max_ctx = number(val, 8192, 131072);
        else if (key == "--chunk") opt.max_tokens = number(val, 1, 4096);
        else if (key == "--vram-reserve") reserve = number(val, 256, 65536);
        else if (key == "--device") opt.device = number(val, 0, 255);
        else if (key == "--kv" && (val == "fp16" || val == "int8")) opt.kv_format = val == "int8";
        else throw std::runtime_error("unsupported: " + key + " " + val);
    }
    std::ifstream input(prompts);
    require(input.good() && !path.empty() && !ple_path.empty(),
            "expected --model PACK --ple-gguf PLE --prompts ID_CSV");
    require(cudaSetDevice(opt.device) == cudaSuccess, "device unavailable");
    Q4File file;
    require(file.open(path, err), err);
    LoadOptions load;
    load.device = opt.device;
    load.load_experts = false;
    GpuModel model;
    require(model.load(file, load, err), err);
    strata::kernels::PleTable ple;
    require(ple.open(ple_path, err, {}), err);
#ifdef STRATA_REFERENCE
    ElasticExperts pool;
#else
    ctx::Pool pool(model);
#endif
    KvElastic kv;
    opt.kv_elastic = &kv;
    Q4Engine engine;
    require(engine.init(model, opt, &ple, err), err);
    std::vector<uint32_t> order;
    require(expert_hot_order(file, order, err), err);
    const auto floor = uint64_t(reserve) << 20;
#ifdef STRATA_REFERENCE
    ElasticOptions eo;
    eo.path = path;
    eo.order = order;
    eo.floor_bytes = floor;
    eo.kv_reserve_bytes = kv.full_bytes_total() - kv.mapped_bytes();
    require(pool.init(file, model, eo, err), err);
    std::printf("Strata pinned_bytes=%llu\n", (unsigned long long)pool.pinned_bytes());
#else
    pool.load(file, order, floor);
#endif
    kv.set_source(&pool);
    std::printf("experts gpu=%d host=%d gpu_bytes=%llu host_bytes=%llu kv=%d ctx=%d chunk=%d\n",
        model.experts_vram, model.experts_host, (unsigned long long)model.expert_vram_bytes,
        (unsigned long long)model.expert_host_bytes, opt.kv_format, opt.max_ctx, opt.max_tokens);

    std::string line;
    int index = 0;
    while (std::getline(input, line)) {
        std::vector<int> ids, output;
        size_t at = 0;
        for (;;) {
            auto end = line.find(',', at);
            ids.push_back(number(std::string_view(line).substr(at, end - at), 0, model.cfg.V - 1));
            require(ids.size() + gen <= size_t(opt.max_ctx), "context overflow");
            if (end == std::string::npos) break;
            at = end + 1;
        }
        output.reserve(gen);
        int token = -1;
        auto start = Clock::now();
        engine.reset();
        auto t0 = Clock::now();
        for (int i = 0; i < int(ids.size());) {
            int n = std::min(opt.max_tokens, int(ids.size()) - i);
            int left = int(ids.size()) - i - n;
            if (left) engine.hint_next(ids.data()+i+n, std::min(left, opt.max_tokens));
            require(engine.forward(ids.data()+i, n, !left, nullptr, err, left ? nullptr : &token), err);
            i += n;
        }
        auto t1 = Clock::now();
        for (int i = 0; i < gen; ++i) {
            require(token >= 0 && token < model.cfg.V, "invalid generated token");
            output.push_back(token);
            if (i + 1 < gen)
                require(engine.forward(&output.back(), 1, 1, nullptr, err, &token), err);
        }
        auto end = Clock::now();
        using Sec = std::chrono::duration<double>;
        std::printf("row %d %zu %.9f %.9f %.9f", index++, ids.size(), Sec(t1-t0).count(),
                    (gen-1)/Sec(end-t1).count(), Sec(end-start).count());
        for (int id : output) std::printf(" %d", id);
        std::puts("");
        std::fflush(stdout);
    }
    require(index > 0 && !input.bad(), "missing or unreadable prompts");
    engine.reset();
#ifndef STRATA_REFERENCE
    pool.report();
#else
    std::printf("%s\n", pool.report().c_str());
#endif
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "q4: %s\n", error.what());
    return 1;
}
