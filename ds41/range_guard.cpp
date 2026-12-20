#include "range_guard.hpp"
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace ctx::ranges {
namespace {
struct Shard {
    uint64_t dev, ino, size;
    std::vector<std::pair<uint64_t, uint64_t>> lazy;
};
std::vector<Shard> shards;
sockaddr_un address{};
std::atomic<bool> failed{false};

bool fetch(uint64_t index, uint64_t off, uint64_t n) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    timeval timeout{180, 0};
    uint64_t msg[] = {index, off, n};
    char reply;
    bool ok = !setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) &&
              !setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout) &&
              !connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof address) &&
              send(fd, msg, sizeof msg, MSG_NOSIGNAL) == sizeof msg &&
              recv(fd, &reply, 1, 0) == 1 && reply == 'K';
    close(fd);
    return ok;
}

size_t identify(int fd) {
    struct stat st{};
    if (!fstat(fd, &st))
        for (size_t i = 0; i < shards.size(); ++i)
            if (shards[i].dev == st.st_dev && shards[i].ino == st.st_ino &&
                shards[i].size == uint64_t(st.st_size)) return i;
    return shards.size();
}
}

std::string start(const std::string& pack) {
    const char* path = std::getenv("CTX_DS41_RANGE_SOCKET");
    if (!path || !*path || std::strlen(path) >= sizeof address.sun_path || active())
        throw std::runtime_error("start range mode with ranges.py");
    address.sun_family = AF_UNIX;
    std::memcpy(address.sun_path, path, std::strlen(path) + 1);
    std::ifstream in(pack + "/.ranges");
    std::string pin;
    size_t count;
    if (!(in >> pin >> count) || pin.size() != 64 || pin.find_first_not_of("0123456789abcdef") != std::string::npos ||
        !count || count > 1024)
        throw std::runtime_error("invalid range descriptor");
    shards.resize(count);
    for (auto& s : shards) {
        size_t nr;
        if (!(in >> s.dev >> s.ino >> s.size >> nr) || !s.size || nr > 65536)
            throw std::runtime_error("invalid range shard");
        s.lazy.resize(nr);
        for (auto& r : s.lazy)
            if (!(in >> r.first >> r.second) || r.first >= r.second || r.second > s.size)
                throw std::runtime_error("invalid lazy span");
    }
    return pin;
}

bool active() { return !shards.empty(); }

void fail() {
    if (active()) failed.store(true);
}

void check() {
    if (failed.load()) throw std::runtime_error("missing or unreadable GGUF range");
}

bool need(int fd, uint64_t off, uint64_t n) {
    if (!active()) return true;
    if (failed.load()) return false;
    const size_t i = identify(fd);
    if (i < shards.size() && n && n <= shards[i].size && off <= shards[i].size - n) {
        for (const auto& r : shards[i].lazy) {
            if (off < r.second && off + n > r.first) {
                if (fetch(i, off, n)) return true;
                fail();
                return false;
            }
        }
        return true;
    }
    fail();
    return false;
}

bool protect(int fd, void* base, uint64_t bytes) {
    if (!active()) return true;
    const size_t i = identify(fd);
    return i < shards.size() && bytes == shards[i].size && !mprotect(base, bytes, PROT_NONE);
}
}
