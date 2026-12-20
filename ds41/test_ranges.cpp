#include "ds4_store.hpp"
#include "ds4_engram_io.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>

using namespace maya::ds4;

static void expect(bool b) {
    if (!b) throw std::runtime_error("unexpected fixture data");
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--ranges") {
        std::puts("ds41-ranges-v1");
        return 0;
    }
    expect(argc == 6 && std::string(argv[1]) == "--ranges");
    const std::string pack = argv[2];
    ctx::ranges::start(pack);
    std::string line, path;
    std::ifstream config(pack + "/ds4.txt");
    while (std::getline(config, line))
        if (line.starts_with("model_dir ")) path = line.substr(10) + "/tiny.gguf";
    const auto fd = os::open_ro(path);
    expect(fd != os::kBadFd);
    auto size = os::file_size(fd);
    void* p = os::map_ro(fd, size);
    expect(p && ctx::ranges::protect(fd, p, size));
    char byte;
    int ends[2];
    expect(pipe(ends) == 0);
    expect(write(ends[1], p, 1) == -1 && errno == EFAULT);
    close(ends[0]);
    close(ends[1]);
    os::unmap(p, size);

    ExpertStore::Geo geo;
    geo.n_exp = 4;
    uint64_t table = 0;
    std::ifstream tensors(pack + "/tensors.txt");
    while (std::getline(tensors, line)) {
        std::istringstream in(line);
        std::string t, name, dtype;
        int file;
        uint64_t off, n;
        if (!(in >> t >> name >> dtype >> file >> off >> n)) continue;
        if (name == "layers.0.engram.embed.weight") table = off;
        for (int r = 0; r < 3; ++r)
            if (name == "layers.0.ffn.experts.0.w" + std::to_string(r+1) + ".weight") {
                geo.file[r] = file;
                geo.off[r] = off;
                geo.bytes[r] = geo.stride[r] = n;
            }
    }
    expect(table != 0);
    const int e = std::stoi(argv[3]);
    const int row = std::stoi(argv[4]);
    ExpertStore::Files files;
    files.buf.push_back(fd);
    files.direct.push_back(os::kBadFd);
    files.paths.push_back(path);
    ExpertStore::Cfg cfg;
    cfg.budget = 1 << 20;
    cfg.readers = 3;
    cfg.floor = 0;
    cfg.grow_room = 0;
    ExpertStore store;
    std::string err;
    if (!store.init(cfg, {geo}, files, err)) throw std::runtime_error(err);
    ExpertStore::Hold hold;
    store.begin(0, &e, 1, hold);
    std::vector<int> got;
    while (store.next(hold, got, true)) {}
    ctx::ranges::check();
    for (int r = 0; r < 3; ++r) {
        auto data = store.mat(hold, 0, r);
        expect(data && geo.bytes[r] == 4096);
        for (size_t i = 0; i < geo.bytes[r]; ++i)
            expect(data[i] == 10 * (r + 1) + e);
    }
    store.release(hold);
    expect(os::pread_par(fd, &byte, 1, geo.off[1] + e * 4096 + 9) && byte == 20 + e);

    EgReader reader;
    EgBatch batch;
    uint8_t data[176];
    reader.start(files.paths, 2);
    batch.reads.push_back({0, table + uint64_t(row) * 176, 176, data});
    reader.submit(batch);
    reader.wait(batch);
    reader.stop();
    ctx::ranges::check();
    expect(batch.ok[0] == 1);
    for (auto b : data) expect(b == row % 251);
    os::close_fd(fd);
    std::puts("verified expert + Engram");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
