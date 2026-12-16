#pragma once
#include "experts.hpp"
#include "q4_elastic.hpp"
#include "strata/core/vmm.hpp"
#include "strata/q4lite/q4_file.hpp"
#include <map>

namespace ctx {
using Chunk = strata::core::VmmChunk;

class Pool final : public strata::q4lite::ChunkPool, public strata::q4lite::ExpertTracker {
    using Model = strata::q4lite::GpuModel;
    Model& model;
    strata::core::VmmRange card;
    uint8_t* backing = nullptr;
    const uint8_t** table = nullptr;
    std::vector<const uint8_t*> pointers;
    std::vector<Slot> slots;
    std::vector<float> counts;
    std::map<uint32_t, std::vector<uint32_t>> classes;
    uint64_t gran = 0;
    int64_t capacity = 0, mapped = 0;
    uint64_t picks = 0, hits = 0, swaps = 0, lent = 0, returned = 0, epochs = 0;
    int pending = 0, calls = 0, previous = 0;
    uint64_t limit() const { return mapped * gran; }
    void publish();
    void upload(uint32_t id);
    void rebalance();
    void read_counts();
public:
    explicit Pool(Model& m) : model(m) {}
    ~Pool() override;
    void load(const strata::q4lite::Q4File&, const std::vector<uint32_t>& order, uint64_t reserve);
    uint64_t granularity() const override { return gran; }
    bool take(int64_t, std::vector<Chunk>&) override;
    void give(const std::vector<Chunk>&) override;
    bool tick(int, cudaStream_t, std::string&) override;
    void report();
};
}
