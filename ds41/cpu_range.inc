        if (ctx::ranges::active()) {
            const auto missing = [](const Ent& en) { return !en.src[0] || !en.src[1] || !en.src[2]; };
            if (std::any_of(ents.begin(), ents.end(), missing)) {
                // The store can decline a slot. Maya normally reads the mapping in that case.
                auto held = ents;
                std::vector<std::vector<uint8_t>> blocks;
                for (auto& en : held) {
                    for (int r = 0; r < 3; ++r) {
                        if (en.src[r]) continue;
                        auto& block = blocks.emplace_back(mx_part_bytes(l, r));
                        const uint64_t off = l.mx_off[r] + uint64_t(en.e) * l.mx_stride[r];
                        if (!pk.read_at(l.mx_file[r], off, block.size(), block.data())) {
                            ctx::ranges::fail();
                            return;
                        }
                        en.src[r] = block.data();
                    }
                }
                return cpu_experts(l, x, held, ldx, ord);
            }
        }
