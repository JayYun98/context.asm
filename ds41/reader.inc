    void reader() {
        std::vector<os::fd_t> own;
        std::vector<char> tried;
        for (;;) {
            Job jobs[ctx::depth];
            int n = 0;
            {
                std::unique_lock<std::mutex> lk(q_mu_);
                q_cv_.wait(lk, [&] { return quit_ || !demand_q_.empty() || !guess_q_.empty(); });
                if (quit_) break;
                auto& q = demand_q_.empty() ? guess_q_ : demand_q_;
                const int limit = demand_q_.empty() ? 1 : ctx::depth;
                const int slot = q.front().slot;
                while (n < limit && !q.empty() && q.front().slot == slot) {
                    jobs[n++] = q.front();
                    q.pop_front();
                }
            }
            ctx::Read reads[ctx::depth];
            bool ok[ctx::depth], direct[ctx::depth]{}, allowed[ctx::depth]{};
            for (int i = 0; i < n; ++i) {
                const Job& j = jobs[i];
                if (cfg_.before_read) cfg_.before_read(ReadNote{j.layer, j.e, j.r, j.guess, j.dst, j.off, j.len});
                const auto f = static_cast<size_t>(j.file);
                allowed[i] = f < files_.buf.size() && ctx::ranges::need(int(files_.buf[f]), j.off, j.len);
                if (!allowed[i]) {
                    reads[i] = {-1, nullptr, 0, 0, 0};
                    continue;
                }
                const auto lead = j.off % kAlign;
                if (!ctx::ranges::active() && f < files_.direct.size() &&
                    files_.direct[f] != os::kBadFd && !no_direct_[f].load()) {
                    direct[i] = true;
                    reads[i] = {int(files_.direct[f]), j.dst, j.off - lead, os::direct_span(j.off, j.len), lead + j.len};
                } else {
                    reads[i] = {f < files_.buf.size() ? int(files_.buf[f]) : -1, j.dst + lead, j.off, j.len, j.len};
                }
            }
            ctx::read_batch(reads, n, ok);
            for (int i = 0; i < n; ++i) {
                const Job& j = jobs[i];
                Slot& sp = slots_[size_t(j.slot)];
                const auto& r = reads[i];
                const bool native = !ok[i] && r.fd >= 0 && ctx::cc_ds41_read(r.fd, r.dst, r.length, r.start, r.minimum);
                if ((ok[i] || native) && direct[i])
                    counts_.direct_bytes.fetch_add(j.len, std::memory_order_relaxed);
                if (allowed[i] && (ok[i] || native || read(j, own, tried)))
                    ctx::account(ok[i], native, j.guess, j.len);
                else {
                    ctx::ranges::fail();
                    sp.bad.store(true, std::memory_order_release);
                }
                sp.left.fetch_sub(1, std::memory_order_acq_rel);
                landed();
            }
        }
        for (auto f : own) os::close_fd(f);
    }
