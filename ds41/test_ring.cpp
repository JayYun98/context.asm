#include "pager.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main() {
    char path[] = "./read-test.XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0 || unlink(path)) return 1;
    std::array<char, 8192> pattern{};
    for (size_t i = 0; i < pattern.size(); ++i) pattern[i] = char(i * 31 + 7);
    if (write(fd, pattern.data(), pattern.size()) != ssize_t(pattern.size())) return 1;
    char page[3][4096]{};
    if (!ctx::cc_ds41_read(fd, page[0], 128, 8100, 92) ||
        std::memcmp(page[0], pattern.data()+8100, 92) ||
        ctx::cc_ds41_read(fd, page[0], 128, 8100, 93) ||
        ctx::cc_ds41_read(fd, page[0], 128, 0, 129) ||
        ctx::cc_ds41_read(-1, page[0], 128, 0, 1) ||
        !ctx::row(fd, page[1], 176, 4135) ||
        std::memcmp(page[1], pattern.data()+4135, 176))
        return 1;
    std::puts("PASS: NASM row, unaligned offset, padding, short read, bad descriptor");
    std::memset(page, 0, sizeof(page));
    ctx::Read reads[] = {{fd, page[0], 53, 256, 256}, {fd, page[1], 8100, 128, 92},
                         {fd, page[2], 8192, 32, 32}};
    bool ok[3];
    ctx::read_batch(reads, 3, ok);
    if (int error = ctx::totals().setup_error) {
        std::fprintf(stderr, "io_uring unavailable: %s\n", std::strerror(error));
        return 77;
    }
    if (!ok[0] || !ok[1] || ok[2] || std::memcmp(page[0], pattern.data()+53, 256) ||
        std::memcmp(page[1], pattern.data()+8100, 92)) return 1;
    reads[1].minimum++;
    reads[2].start = 17;
    ctx::read_batch(reads, 3, ok);
    if (!ok[0] || ok[1] || !ok[2] || std::memcmp(page[2], pattern.data()+17, 32)) return 1;
    close(fd);
    std::puts("PASS: batched io_uring reads, aligned tail, short read, EOF and queue reuse");
}
