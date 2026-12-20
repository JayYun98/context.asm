#pragma once
#include <cstdint>
#include <string>

namespace ctx::ranges {
#ifdef CTX_DS41_RANGES
std::string start(const std::string& pack);
bool active();
bool need(int fd, uint64_t off, uint64_t n);
bool protect(int fd, void* base, uint64_t bytes);
void fail();
void check();
#else
inline bool active() { return false; }
inline void check() {}
inline void fail() {}
inline bool need(int, uint64_t, uint64_t) { return true; }
#endif
}
