#include "ds4_model.hpp"
#include "pager.hpp"
#include "range_guard.hpp"
#include "../../context.h"
#include <openssl/sha.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using maya::ds4::Model;
using Clock = std::chrono::steady_clock;
constexpr uint64_t MiB = 1ULL << 20;
constexpr uint64_t record = 512 * MiB;
constexpr int slots = 2;

static int number(const std::string& s, int lo, int hi) {
    int v;
    auto end = s.data() + s.size();
    auto r = std::from_chars(s.data(), end, v);
    if (r.ec != std::errc{} || r.ptr != end || v < lo || v > hi)
        throw std::runtime_error("integer outside allowed range: " + s);
    return v;
}

struct Budget {
    uint64_t ram, rows, prefix, experts;
    Budget(int gb, bool checkpoints) {
        ram = uint64_t(gb) * 1000000000;
        rows = std::min<uint64_t>(256 * MiB, (ram / 64 / MiB) * MiB);
        // Two resident records, one scratch, one host payload and the ID arena.
        prefix = checkpoints ? (slots + 2) * record + 4 * MiB : 0;
        if (ram < prefix + rows + 1000000000) throw std::runtime_error("tier budget too small");
        experts = ram - prefix - rows;
    }
};

class Prefix {
    cc_cache *cache = nullptr;
    int dir = -1;
    std::vector<uint8_t> state;
public:
    Prefix() = default;
    Prefix(const Prefix&) = delete;
    ~Prefix() {
        if (cache) cc_destroy(cache);
        if (dir >= 0) close(dir);
    }
    void open(Model& m, const char *path, int context, const std::string& pin) {
        dir = ::open(path, O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        struct stat st{};
        if (dir < 0 || fstat(dir, &st) || st.st_uid != geteuid() || (st.st_mode & 077))
            throw std::runtime_error("expected own private checkpoint directory (0700)");
        const auto id = "context-ds41/v1/e625ac9a/" + std::to_string(context) + "/" + m.slot_identity() + pin;
        uint8_t domain[32];
        SHA256(reinterpret_cast<const uint8_t*>(id.data()), id.size(), domain);
        cache = cc_create(slots, record, domain);
        if (!cache || !cc_bind(cache, dir, 8)) throw std::runtime_error("cannot bind cache");
        state.resize(record);
    }
    size_t feed(Model& m, const std::vector<int>& ids) {
        m.reset();
        std::string err;
        if (!cache || ids.size() < 2) {
            if (!m.feed_mark(ids.data(), ids.size(), 1, 1, err)) throw std::runtime_error(err);
            return 0;
        }
        const auto *key = reinterpret_cast<const uint32_t*>(ids.data());
        const size_t end = ids.size() - 1;
        state.resize(record);
        auto hit = cc_match(cache, key, end, state.data(), state.size());
        if (hit.tokens) {
            if (!m.slot_load(state.data(), hit.bytes, hit.tokens, err) ||
                m.tokens().size() != hit.tokens ||
                !std::equal(m.tokens().begin(), m.tokens().end(), ids.begin()))
                throw std::runtime_error("invalid restored prefix: " + err);
            std::cerr << "restore tier=" << cc_tier(cache) << " tokens=" << hit.tokens
                      << " bytes=" << hit.bytes << '\n';
        }
        if (hit.tokens < end) {
            if (!m.feed(ids.data() + hit.tokens, end - hit.tokens, 0, err))
                throw std::runtime_error(err);
            ctx::ranges::check();
            const auto bytes = m.slot_save(state, err);
            if (!bytes || !cc_put(cache, key, end, state.data(), bytes) || cc_status(cache) < 0)
                throw std::runtime_error("checkpoint save failed: " + err);
            std::cerr << "saved tokens=" << end << " bytes=" << bytes << '\n';
            if (!m.slot_load(state.data(), bytes, end, err)) throw std::runtime_error(err);
        }
        if (!m.feed(&ids.back(), 1, 1, err)) throw std::runtime_error(err);
        return hit.tokens;
    }
};

static void serve(Model& m, Prefix& cache) {
    std::cout << "READY " << m.max_context() << " stop" << std::endl;
    std::string line, err;
    while (std::getline(std::cin, line) && line != "QUIT") {
        std::istringstream req(line);
        std::string op, count, list, extra, item;
        if (!(req >> op >> count >> list) || op != "GEN" || req >> extra || list.back() == ',')
            throw std::runtime_error("expected GEN count id,id,...");
        int n = number(count, 1, m.max_context());
        std::istringstream in(list);
        std::vector<int> ids;
        while (std::getline(in, item, ',')) ids.push_back(number(item, 0, m.vocab() - 1));
        if (ids.empty() || ids.size() + n > size_t(m.max_context()))
            throw std::runtime_error("context exceeded");
        auto t0 = Clock::now();
        const size_t reused = cache.feed(m, ids);
        Clock::time_point first;
        for (int i = 0, tok = 0; i < n; ++i) {
            if (i && !m.step(tok, true, err)) throw std::runtime_error(err);
            ctx::ranges::check();
            tok = m.sample(0, 1, 64, 0, 0, i);
            if (tok < 0 || tok >= m.vocab()) throw std::runtime_error("bad token");
            if (!i) first = Clock::now();
            std::cout << "T " << tok << std::endl;
        }
        using Ms = std::chrono::duration<double, std::milli>;
        double decode = Ms(Clock::now() - first).count();
        const auto& s = m.stats();
        auto io = ctx::totals();
        std::cerr << "tier ring=" << io.ring << " native=" << io.native << " native_rows=" << io.engram
                  << " fallback=" << io.fallback << " errno=" << io.setup_error
                  << " bytes=" << io.bytes << " prefetch=" << io.ahead << " slots=" << s.store_slots
                  << " held=" << s.store_held << " hits=" << s.store_hits << " misses=" << s.store_misses
                  << " evicted=" << s.store_evicted << " failed=" << s.store_failed << " wait_ms=" << s.store_wait_ms
                  << " cpu=" << s.cpu_experts << " experts=" << s.experts << " skipped=" << s.skipped
                  << " rows=" << s.eg_rows << " row_hits=" << s.eg_hits << " row_reads=" << s.eg_reads
                  << " swap_out=" << s.store_put << " lent_back=" << s.lent_back
                  << " ahead_used=" << s.store_guess_used << " cpu_ms=" << s.cpu_ms << '\n';
        if (s.skipped || s.store_failed) throw std::runtime_error("expert skipped or unreadable");
        std::cout << "DONE " << n << ' ' << ids.size() << ' ' << Ms(first-t0).count() << ' ' << decode
                  << " length 0 0 " << reused << " 0 0" << std::endl;
    }
}

int main(int argc, char **argv) try {
    std::string pin;
    if (argc >= 2 && std::string(argv[1]) == "--ranges") {
#ifdef CTX_DS41_RANGES
        if (argc == 2) {
            std::cout << "ds41-ranges-v1\n";
            return 0;
        }
        pin = ctx::ranges::start(argv[2]);
        --argc;
        ++argv;
#else
        throw std::runtime_error("rebuild with CTX_DS41_RANGES=ON");
#endif
    }
    if (argc != 5 && argc != 6)
        throw std::runtime_error("usage: context-ds41 PACK CPU_THREADS CACHE_GB CONTEXT [PRIVATE_DIR]");
    const Budget b(number(argv[3], 2, 4096), argc == 6);
    maya::ds4::Options o;
    o.pack = argv[1];
    if (!ctx::ranges::active() && !access((o.pack + "/.ranges").c_str(), F_OK))
        throw std::runtime_error("sparse weights require ranges.py");
    if (ctx::ranges::active()) {
        o.vram_experts = 0;
        o.expert_cache = false;
    }
    o.gpus = {0};
    o.cpu_threads = number(argv[2], 1, 512);
    o.max_context = number(argv[4], 32, 1048576);
    if (const char *v = std::getenv("CTX_DS41_RESERVE_MIB")) {
        o.reserve_mib = number(v, 0, 1048576);
        o.reserve_given = true;
    }
    if (const char *v = std::getenv("CTX_DS41_PROFILE")) o.profile = v;
    o.vision = o.dspark = false;
    o.profile_readonly = true;
    o.mmap_experts = 1;
    o.ssd_cache_gb = double(b.experts) / 1e9;
    if (setenv("DS4_ENGRAM_CACHE_MB", std::to_string(b.rows / MiB).c_str(), 1))
        throw std::runtime_error("cannot set Engram budget");
    std::cerr << "context-ds41 RAM=" << b.ram << " prefix=" << b.prefix << " rows=" << b.rows
              << " experts=" << b.experts << " context=" << o.max_context << '\n';
    Model model;
    std::string err;
    if (!model.load(o, err)) throw std::runtime_error(err);
    ctx::ranges::check();
    std::cerr << model.describe();
    Prefix cache;
    if (argc == 6) cache.open(model, argv[5], o.max_context, pin);
    serve(model, cache);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "context-ds41: " << e.what() << '\n';
    return 1;
}
