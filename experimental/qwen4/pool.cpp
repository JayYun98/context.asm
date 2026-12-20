#include "pool.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <stdexcept>

namespace ctx {
namespace core = strata::core;
using namespace strata::q4lite;

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

Pool::~Pool() {
    cudaDeviceSynchronize();
    model.tracker = nullptr;
    model.d_slab_ptrs = nullptr;
    model.d_sec4 = nullptr;
    cudaFree(model.d_usage);
    model.d_usage = nullptr;
    cudaFree(table);
    cudaFreeHost(backing);
}

void Pool::upload(uint32_t id) {
    auto s = slots[id];
    check(cudaMemcpy(card.base() + s.offset, backing + model.experts[id].off,
                     s.bytes, cudaMemcpyHostToDevice));
}

void Pool::publish() {
    model.experts_vram = 0;
    model.expert_vram_bytes = 0;
    for (size_t k = 0; k < slots.size(); ++k) {
        auto s = slots[k];
        bool on = s.resident(limit());
        model.expert_in_vram[k] = on;
        pointers[k] = on ? card.base() + s.offset : backing + model.experts[k].off;
        if (on) {
            ++model.experts_vram;
            model.expert_vram_bytes += s.bytes;
        }
    }
    model.experts_host = int(slots.size()) - model.experts_vram;
    model.expert_host_bytes = model.expert_bytes - model.expert_vram_bytes;
    check(cudaMemcpy(table, pointers.data(), pointers.size() * sizeof(*table), cudaMemcpyHostToDevice));
}

void Pool::load(const Q4File& f, const std::vector<uint32_t>& order, uint64_t reserve) {
    std::string err;
    if (!f.validate_directory(err)) throw std::runtime_error(err);
    const auto& cfg = model.cfg;
    const size_t n = size_t(cfg.n_layers) * cfg.n_exp;
    const uint64_t total = f.section_bytes(4);
    if (!core::vmm_available() || !total || !n || n != order.size() || backing)
        throw std::runtime_error("need CUDA VMM and one complete STRP order");
    gran = core::vmm_granularity();
    if (!gran) throw std::runtime_error("no VMM granularity");
    model.experts.resize(n);
    model.expert_in_vram.resize(n);
    model.expert_bytes = total;
    counts.resize(n);
    slots.resize(n);
    pointers.resize(n);
    uint64_t cursor = 0;
    for (uint32_t id : order) {
        if (id >= n || slots[id].bytes) throw std::runtime_error("invalid STRP order");
        auto en = f.expert(id / cfg.n_exp, id % cfg.n_exp);
        if (!en.body_bytes || en.body_bytes > INT_MAX || en.body_bytes > total - cursor)
            throw std::runtime_error("invalid expert size");
        auto& d = model.experts[id];
        d.off = en.body_offset;
        d.gu_code = en.gu_code_id;
        d.dn_code = en.dn_code_id;
        d.dn_off = int(en.dn_offset);
        d.body_bytes = int(en.body_bytes);
        model.min_code = std::min({model.min_code, d.gu_code, d.dn_code});
        model.has_code[d.gu_code & 15] = model.has_code[d.dn_code & 15] = true;
        slots[id] = {cursor, uint32_t(en.body_bytes), 0, 0};
        classes[slots[id].bytes].push_back(id);
        cursor += en.body_bytes;
    }
    if (cursor != total) throw std::runtime_error("incomplete expert pool");

    // Each slab has one immutable backing copy, even while resident. A promotion
    // needs only H2D. Eviction redirects the table, with no D2H or file reads.
    check(cudaMallocHost(&backing, total));
    for (uint64_t at = 0; at < total;) {
        auto bytes = std::min<uint64_t>(total - at, 64ull << 20);
        if (!f.reader().read_at(f.section_offset(4) + at, backing + at, bytes, err))
            throw std::runtime_error(err);
        at += bytes;
    }
    check(cudaMalloc(&model.d_experts, n * sizeof(ExpertDesc)));
    check(cudaMemcpy(model.d_experts, model.experts.data(), n * sizeof(ExpertDesc), cudaMemcpyHostToDevice));
    check(cudaMalloc(reinterpret_cast<void**>(&table), n * sizeof(*table)));
    check(cudaMalloc(&model.d_usage, n * sizeof(float)));
    check(cudaMemset(model.d_usage, 0, n * sizeof(float)));
    size_t available, physical;
    check(cudaMemGetInfo(&available, &physical));
    const uint64_t needed = (total + gran - 1) / gran;
    capacity = std::min<uint64_t>(needed, available > reserve ? (available - reserve) / gran : 0);
    if (!capacity || !card.reserve(capacity * gran) ||
        !card.map_range(0, capacity, [] { return Chunk(0); }))
        throw std::runtime_error("cannot map expert pool");
    mapped = capacity;
    for (auto id : order) if (slots[id].resident(limit())) upload(id);
    publish();
    model.d_sec4 = card.base();
    model.d_slab_ptrs = table;
    model.tracker = this;
    std::printf("context.asm slots=%zu pinned_bytes=%llu card_bytes=%llu granularity=%llu\n",
                n, (unsigned long long)total, (unsigned long long)limit(), (unsigned long long)gran);
}

// Read counters before ownership changes, so a later transfer cannot change
// which tier served an earlier pick.
void Pool::read_counts() {
    check(cudaMemcpy(counts.data(), model.d_usage, counts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(cudaMemset(model.d_usage, 0, counts.size() * sizeof(float)));
    uint64_t resident;
    picks += cc_observe(slots.data(), slots.size(), counts.data(), limit(), &resident);
    hits += resident;
    ++epochs;
    pending = calls = 0;
}

void Pool::rebalance() {
    unsigned moved = 0;
    for (const auto& entry : classes) {
        std::vector<uint32_t> cold, hot;
        for (auto k : entry.second) {
            if (slots[k].resident(limit())) cold.push_back(k);
            else if (slots[k].offset >= limit() && slots[k].heat >= 2) hot.push_back(k);
        }
        auto less = [&](uint32_t a, uint32_t b) {
            return slots[a].heat != slots[b].heat ? slots[a].heat < slots[b].heat : a < b;
        };
        const size_t n = std::min<size_t>({cold.size(), hot.size(), 64 - moved});
        if (!n) continue;
        std::partial_sort(cold.begin(), cold.begin() + n, cold.end(), less);
        std::partial_sort(hot.begin(), hot.begin() + n, hot.end(),
                          [&](uint32_t a, uint32_t b) { return less(b, a); });
        for (size_t i = 0; i < n; ++i) {
            if (!cc_exchange(&slots[cold[i]], &slots[hot[i]], limit())) break;
            upload(hot[i]);
            ++moved;
        }
    }
    if (moved) publish();
    swaps += moved;
}

bool Pool::tick(int n, cudaStream_t stream, std::string&) {
    pending += previous;
    previous = n;
    if (++calls < 32 && pending < 256) return true;
    check(cudaStreamSynchronize(stream));
    read_counts();
    rebalance();
    return true;
}

bool Pool::take(int64_t n, std::vector<Chunk>& out) {
    if (n < 0 || n > mapped) return false;
    if (!n) return true;
    check(cudaDeviceSynchronize());
    read_counts();
    previous = 0;
    int64_t old = mapped;
    mapped -= n;
    publish();
    while (old > mapped) {
        auto handle = card.unmap(--old);
        if (!handle) throw std::runtime_error("failed to release expert chunk");
        out.push_back(handle);
        ++lent;
    }
    return true;
}

void Pool::give(const std::vector<Chunk>& back) {
    check(cudaDeviceSynchronize());
    read_counts();
    previous = 0;
    uint64_t before = limit();
    for (auto h : back) {
        if (mapped == capacity) {
            core::vmm_chunk_free(h);
            continue;
        }
        if (!card.map_range(mapped, mapped + 1, [h]{ return h; }))
            throw std::runtime_error("failed to remap KV chunk");
        ++mapped;
        ++returned;
    }
    if (limit() == before) return;
    for (size_t i = 0; i < slots.size(); ++i)
        if (!slots[i].resident(before) && slots[i].resident(limit())) upload(i);
    publish();
}

void Pool::report() {
    check(cudaDeviceSynchronize());
    read_counts();
    std::printf("context.asm epochs=%llu picks=%llu on_card=%llu swaps=%llu lent=%llu returned=%llu\n",
        (unsigned long long)epochs, (unsigned long long)picks, (unsigned long long)hits,
        (unsigned long long)swaps, (unsigned long long)lent, (unsigned long long)returned);
}
} // namespace ctx
