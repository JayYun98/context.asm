#include "driver.hpp"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

using json = nlohmann::json;
using std::runtime_error;
using std::string;

static uint64_t number(const char *s) {
    uint64_t n;
    const auto end = s + std::strlen(s);
    const auto parsed = std::from_chars(s, end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw runtime_error("expected a non-negative integer");
    return n;
}

settings::settings(int argc, char **argv) : model(argv[1]), path(argv[2]) {
    int positional = 0;
    bool configured = false;
    for (int i = 3; i < argc; ++i) {
        const string flag = argv[i];
        if (flag == "--paged") paged = true;
        else if (flag == "--boundary") {
            if (++i == argc) throw runtime_error("missing --boundary value");
            boundary = argv[i];
            if (boundary != "auto" && boundary != "prompt" && boundary != "chunk32")
                throw runtime_error("--boundary must be auto, prompt or chunk32");
        }
        else if (flag == "--checkpoint-at") {
            if (++i == argc) throw runtime_error("missing checkpoint position");
            const auto n = number(argv[i]);
            if (!n || n >= 512 || n % 32)
                throw runtime_error("--checkpoint-at must be a multiple of 32 in 32..480");
            cuts.push_back(static_cast<int>(n));
        }
        else if (flag == "--tier-costs") {
            if (i + 3 >= argc || costs.token) throw runtime_error("expected --tier-costs RAM FILE TOKEN once");
            costs.ram = number(argv[++i]);
            costs.file = number(argv[++i]);
            costs.token = number(argv[++i]);
            if (!costs.token) throw runtime_error("TOKEN must be positive");
        }
        else if (flag == "--admit") {
            if (i + 3 >= argc || admission) throw runtime_error("expected --admit HITS WRITE RETAIN once");
            admission = true;
            hits = number(argv[++i]);
            write = number(argv[++i]);
            retain = number(argv[++i]);
        }
        else if (flag == "--lookahead") lookahead = true;
        else if (flag == "--stats") stats = true;
        else if (flag.compare(0, 2, "--") == 0) {
            if (++i >= argc) throw runtime_error("missing value for " + flag);
            configured = true;
            if (flag == "--ram-bytes") options.ram_bytes = number(argv[i]);
            else if (flag == "--storage-bytes") options.storage_bytes = number(argv[i]);
            else if (flag == "--page-bytes") options.page_bytes = number(argv[i]);
            else if (flag == "--record-limit") options.record_limit = number(argv[i]);
            else if (flag == "--slots") options.slots = number(argv[i]);
            else if (flag == "--io") {
                const string mode = argv[i];
                if (mode == "auto") options.io = CC_IO_AUTO;
                else if (mode == "worker") options.io = CC_IO_WORKER;
                else if (mode == "ring") options.io = CC_IO_RING;
                else throw runtime_error("--io must be auto, ring or worker");
            } else throw runtime_error("unknown option " + flag);
        } else if (positional == 0) {
            const auto n = number(argv[i]);
            if (n < 1 || n > 256) throw runtime_error("tokens must be in 1..256");
            steps = static_cast<int>(n);
            ++positional;
        } else if (positional++ == 1) scope = argv[i];
        else throw runtime_error("unexpected positional argument");
    }
    // Splitting an arbitrary prefix changes the batch shape even on a
    // KV-only model. Preserve the unsplit control unless both sides use
    // the explicit fixed microbatch profile.
    if (boundary == "auto") boundary = "prompt";
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    if (admission && !costs.token) throw runtime_error("--admit requires --tier-costs");
    if ((costs.token || !cuts.empty()) && (!paged || boundary != "chunk32" || lookahead))
        throw runtime_error("checkpoint policy requires --paged --boundary chunk32 without lookahead");
    if (!paged && (configured || lookahead || stats))
        throw runtime_error("tier options require --paged");
    if (paged && (!std::strcmp(path, "-") || !options.storage_bytes))
        throw runtime_error("--paged requires a cache directory and file capacity");
}

store::~store() {
    if (cache) cc_destroy(cache);
    if (fd >= 0) close(fd);
}

static void check_layout(int fd, bool paged) {
    int copy = openat(fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (copy < 0) throw runtime_error("cannot scan cache directory");
    auto *dir = fdopendir(copy);
    if (!dir) {
        close(copy);
        throw runtime_error("cannot scan cache directory");
    }
    bool conflict = false;
    errno = 0;
    while (auto *item = readdir(dir)) {
        const char *name = item->d_name;
        if (paged ? (!std::strncmp(name, "ctx-", 4) && std::strlen(name) == 12 &&
                     std::strspn(name + 4, "0123456789abcdef") == 8)
                  : (!std::strcmp(name, "ctx.index") || !std::strcmp(name, "ctx.pages"))) {
            conflict = true;
            break;
        }
    }
    int error = errno;
    closedir(dir);
    if (error) throw runtime_error("failed to read cache directory");
    if (conflict) throw runtime_error("different cache format; choose a new directory or use ctx migrate");
}

void store::open_dir(const std::array<uint8_t, 32> &domain) {
    if (mkdir(args.path, 0700) && errno != EEXIST) throw runtime_error("cannot create cache directory");
    fd = open(args.path, O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) throw runtime_error("cannot open cache directory");
    check_layout(fd, args.paged);
    cache = args.paged ? cc_create_paged(&args.options, domain.data())
                       : cc_create(1, 128ull << 20, domain.data());
    if (!cache) throw runtime_error("invalid cache configuration or insufficient memory");
    if (!cc_bind(cache, fd, args.options.slots)) {
        if (cc_status(cache) == -EXDEV)
            throw runtime_error("incompatible cache domain or layout; use a separate directory");
        throw runtime_error("cannot bind cache: " + string(std::strerror(-cc_status(cache))));
    }
    if (args.costs.token && cc_tier_set_costs(cache, &args.costs))
        throw runtime_error("cannot set tier costs");
}

cc_prefix_plan store::plan(const uint32_t *ids, size_t count, size_t limit) const {
    cc_prefix_plan choice{};
    if (cc_tier_plan_prefix(cache, {ids, count}, limit, 32, &choice) < 0)
        throw runtime_error("cannot plan prefix restore");
    return choice;
}

bool store::admit(const uint32_t *ids, size_t cut, size_t bytes, bool retry) const {
    if (!retry && cc_key_size(cache, {ids, cut}) > 0) return false;
    if (!args.admission) return true;
    // Estimate a future visit ending at this cut. Exclude a failed cut.
    const auto best = plan(ids, cut, retry ? cut - 1 : cut);
    using price = unsigned __int128;
    const price pages = (bytes + args.options.page_bytes - 1) / args.options.page_bytes;
    const bool fits = pages * args.options.page_bytes <= args.options.ram_bytes;
    const price restore = pages * (fits ? args.costs.ram : args.costs.file);
    if (restore >= best.total) return false;
    return (best.total - restore) * args.hits > pages * (price(args.write) + args.retain);
}

size_t store::target(size_t count) const {
    if (args.boundary == "prompt" || !count) return count;
    return (count - 1) / 32 * 32;
}

void store::submit(const uint32_t *ids, size_t count) {
    if (!args.lookahead || !target(count)) return;
    pending = args.boundary == "prompt" ? cc_submit_exact(cache, ids, count)
                                        : cc_submit(cache, ids, target(count));
    if (!pending && args.options.io == CC_IO_RING) {
        cc_metrics m{};
        if (!cc_metrics_read(cache, &m) && m.ring_error)
            throw runtime_error("io_uring unavailable: " + string(std::strerror(-m.ring_error)));
    }
}

void store::poll(bool wait) {
    if (!pending) return;
    const int64_t n = cc_complete(cache, wait);
    if (n == -EAGAIN) return;
    if (n < 0) throw runtime_error("prefetch completion failed");
    pending = false;
    prefetched = n;
}

static json metrics(cc_cache *cache) {
    cc_metrics m{};
    if (cc_metrics_read(cache, &m)) throw runtime_error("cannot read paged cache counters");
    return {
        {"checkpoints", m.checkpoints}, {"logical_bytes", m.logical_bytes},
        {"references", m.references}, {"unique_pages", m.unique_pages},
        {"ram_bytes", m.ram_bytes}, {"storage_bytes", m.storage_bytes},
        {"device_bytes", m.device_bytes}, {"ram_limit", m.ram_limit},
        {"storage_limit", m.storage_limit}, {"device_limit", m.device_limit},
        {"requests", m.requests}, {"misses", m.misses},
        {"ram_hits", m.ram_hits}, {"file_hits", m.file_hits},
        {"device_hits", m.device_hits}, {"mixed_hits", m.mixed_hits},
        {"reused_tokens", m.reused_tokens}, {"captures", m.captures},
        {"forks", m.forks}, {"shared_pages", m.shared_pages},
        {"evictions", m.evictions}, {"read_bytes", m.read_bytes},
        {"written_bytes", m.written_bytes}, {"uploads", m.uploads},
        {"downloads", m.downloads}, {"rejected", m.rejected},
        {"ring_reads", m.ring_reads}, {"worker_reads", m.worker_reads},
        {"discarded", m.discarded}, {"ring_error", m.ring_error},
        {"device_errors", m.device_errors}, {"device_evictions", m.device_evictions},
        {"uploaded_bytes", m.uploaded_bytes}, {"downloaded_bytes", m.downloaded_bytes},
    };
}

// Transient snapshot for readers. Directory catalog publication is independent.
static void publish_stats(int dir, const string &data) {
    const string temp = ".ctx.stats." + std::to_string(getpid());
    int out = openat(dir, temp.c_str(), O_CREAT | O_WRONLY | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (out < 0) throw runtime_error("cannot create cache stats snapshot");
    size_t pos = 0;
    while (pos < data.size()) {
        const ssize_t n = write(out, data.data() + pos, data.size() - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        pos += static_cast<size_t>(n);
    }
    if (close(out) || pos != data.size() ||
        renameat(dir, temp.c_str(), dir, "ctx.stats.json")) {
        unlinkat(dir, temp.c_str(), 0);
        throw runtime_error("cannot publish cache stats snapshot");
    }
}

void store::report(json &row) {
    if (!args.paged) return;
    row["cache"] = metrics(cache);
    if (!args.stats) return;
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    json snapshot{{"schema", 1}, {"sequence", ++sequence}, {"pid", getpid()},
                  {"time_ms", std::chrono::duration_cast<std::chrono::milliseconds>(now).count()},
                  {"page_bytes", args.options.page_bytes}, {"cache", row.at("cache")}};
    for (const char *name : {"source", "reused", "prefill_tokens", "prompt_tokens", "ttft_us",
                             "lookup_us", "prefetched", "generation_us", "decode_tps", "steps"})
        snapshot[name] = row.at(name);
    publish_stats(fd, snapshot.dump() + "\n");
}
