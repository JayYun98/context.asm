#pragma once

#include "checkpoint.hpp"
#include "driver.hpp"
#include <algorithm>
#include <cerrno>
#include <memory>
#include <new>

struct cut_writer {
    store &db;
    const uint32_t *ids;
    uint64_t saved = 0, publications = 0;
    int64_t status = 0;
    std::vector<int> accepted, skipped;

    cut_writer(store &s, const uint32_t *ids) : db(s), ids(ids) {}

    void capture(llama_context *ctx, size_t cut, bool retry) {
        if (status) return;
        const auto &a = db.args;
        const auto size = a.admission || a.batch_bytes ? llama_state_seq_get_size(ctx, 0) : 0;
        if ((a.costs.token || !a.cuts.empty()) && !admit(cut, size, retry)) {
            skipped.push_back(cut);
            return;
        }
        if (a.batch_bytes && size && context_asm::at_boundary(ctx, cut)) {
            // Limit both the serialized and page-rounded sums. A single
            // larger state can still take the normal direct capture path.
            const auto bytes = size + CC_HEADER_BYTES + cut * sizeof(*ids);
            const auto pages = page_count(size) * a.options.page_bytes;
            const auto limit = std::min(a.options.storage_bytes, a.batch_bytes);
            if (bytes <= a.options.record_limit && bytes <= a.batch_bytes && pages <= limit) {
                if (items.size() >= a.options.slots || raw + bytes > a.batch_bytes ||
                    rounded + pages > limit) flush();
                if (status) return;
                std::unique_ptr<uint8_t[]> buffer(new (std::nothrow) uint8_t[size]);
                if (buffer) {
                    if (llama_state_seq_get_data(ctx, buffer.get(), size, 0) != size) {
                        flush();
                        if (!status) status = -EIO;
                        return;
                    }
                    items.push_back({{ids, cut}, buffer.get(), size});
                    buffers.push_back(std::move(buffer));
                    raw += bytes;
                    rounded += pages;
                    return;
                }
            }
        }
        flush();
        if (status) return;
        const auto n = context_asm::capture(ctx, db.cache, ids, cut);
        status = cc_status(db.cache);
        if (n) {
            saved += n;
            ++publications;
            if (a.costs.token || !a.cuts.empty()) accepted.push_back(cut);
        }
    }

    void flush() {
        if (items.empty()) return;
        const auto rc = cc_put_many(db.cache, items.data(), items.size());
        status = rc ? rc : cc_status(db.cache);
        if (!rc) {
            ++publications;
            for (const auto &item : items) {
                accepted.push_back(item.key.count);
                saved += item.bytes;
            }
        }
        items.clear();
        buffers.clear();
        raw = rounded = 0;
    }

private:
    std::vector<cc_put_item> items;
    std::vector<std::unique_ptr<uint8_t[]>> buffers;
    uint64_t raw = 0, rounded = 0;

    uint64_t page_count(uint64_t bytes) const {
        const auto unit = db.args.options.page_bytes;
        return (bytes + unit - 1) / unit;
    }

    using price = unsigned __int128;
    price restore_price(uint64_t bytes) const {
        const auto &a = db.args;
        const auto pages = page_count(bytes);
        return price(pages) * (pages * a.options.page_bytes <= a.options.ram_bytes
                               ? a.costs.ram : a.costs.file);
    }

    bool admit(size_t cut, size_t bytes, bool retry) const {
        if (!retry && cc_key_size(db.cache, {ids, cut}) > 0) return false;
        const auto &a = db.args;
        if (!a.admission) return true;
        price best = db.plan(ids, cut, retry ? cut - 1 : cut).total;
        // Earlier cuts for this same prompt are not in the catalog yet.
        for (const auto &item : items) {
            const auto suffix = price(cut - item.key.count) * a.costs.token;
            best = std::min(best, restore_price(item.bytes) + suffix);
        }
        const price restore = restore_price(bytes);
        return restore < best &&
               (best - restore) * a.hits > page_count(bytes) * (price(a.write) + a.retain);
    }
};
