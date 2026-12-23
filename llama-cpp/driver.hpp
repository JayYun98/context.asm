#pragma once

#include "paged.h"
#include <nlohmann/json.hpp>
#include <array>
#include <string>
#include <vector>

struct settings {
    const char *model, *path, *scope = "default";
    int steps = 32;
    bool paged = false, lookahead = false, stats = false;
    std::string boundary = "auto";
    std::vector<int> cuts;
    cc_tier_costs costs{};
    bool admission = false;
    uint64_t hits = 0, write = 0, retain = 0;
    cc_options options{8, 128ull << 20, 65536, 64ull << 20, 512ull << 20, CC_IO_AUTO};

    settings(int argc, char **argv);
};

// Own the directory and native cache together. Lookahead is opt-in for
// finite prompt streams. Normal interactive input never waits for a second line.
struct store {
    const settings &args;
    int fd = -1;
    cc_cache *cache = nullptr;
    uint64_t sequence = 0;
    int64_t prefetched = 0;
    bool pending = false;

    explicit store(const settings &config) : args(config) {}
    store(const store &) = delete;
    store &operator=(const store &) = delete;
    ~store();

    void open_dir(const std::array<uint8_t, 32> &domain);
    size_t target(size_t count) const;
    cc_prefix_plan plan(const uint32_t *ids, size_t count, size_t limit) const;
    bool admit(const uint32_t *ids, size_t cut, size_t bytes, bool retry) const;
    void submit(const uint32_t *ids, size_t count);
    void poll(bool wait);
    void report(nlohmann::json &row);
};
