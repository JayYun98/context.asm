#pragma once
#include <cstdint>
#include <cstddef>

struct Slot {
    uint64_t offset;
    uint32_t bytes;
    uint32_t heat;
    uint64_t picks;
    bool resident(uint64_t mapped) const { return offset + bytes <= mapped; }
};
static_assert(sizeof(Slot) == 24 && offsetof(Slot, picks) == 16);
extern "C" uint64_t cc_observe(Slot*, size_t, const float*, uint64_t, uint64_t*);
extern "C" int cc_exchange(Slot*, Slot*, uint64_t);
