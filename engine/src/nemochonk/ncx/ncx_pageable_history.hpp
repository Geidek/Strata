// Independent, opt-in placement histories. Only aggregate counts leave the process.
// Neither file supplies model inputs or changes the router's selected experts.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

struct PageableHistory {
    std::filesystem::path file;
    std::vector<uint16_t> hits;
    unsigned pending = 0;

    void start(const std::string& model, uint64_t bytes, unsigned profile, size_t count,
               std::vector<int>& order, size_t nonresident, unsigned long pid) {
        const char* mode = std::getenv("NCX_RAM_HISTORY");
        if (!mode || std::string(mode) != "1" || !count || !nonresident) return;
        if (!load(model, bytes, profile, count, pid, "v1-")) return;
        // Stable ties retain the pack prior. Leave GPU copies at the tail.
        std::stable_sort(order.begin(), order.begin() + nonresident,
                         [&](int a, int b) { return hits[a] > hits[b]; });
        for (auto& h : hits) h /= 2;
        std::fprintf(stderr, "[ncx] pageable history: loaded\n");
    }

    // Count all single-row selections, including hits on either GPU. A separate
    // file is essential: CPU-only misses are biased by the previous placement.
    template<class Pack>
    void start_routes(Pack& pack, int topk, unsigned long pid) {
        const char* mode = std::getenv("NCX_PEER_HISTORY");
        if (!mode || (std::string(mode) != "1" && std::string(mode) != "record")) return;
        const size_t n = pack.experts.size(), width = pack.n_experts;
        if (!width || !n || n % width || topk <= 0) return;
        if (!load(pack.path, pack.size, pack.profile, n, pid, "routes-v1-")) return;
        if (std::string(mode) == "1") {
            // Require at least 64 complete steps per layer. Blend in 128
            // pseudo-observations of the pack prior to limit short-run bias.
            std::vector<float> priority(n);
            for (size_t base = 0; base < n; base += width) {
                unsigned total = 0;
                float mass = 0;
                for (size_t i = base; i < base + width; ++i) {
                    total += hits[i];
                    mass += pack.experts[i].p_hit;
                }
                if (total < 64u * topk) return;
                const float weight = 128.f * topk;
                for (size_t i = base; i < base + width; ++i) {
                    const float prior = mass > 0 ? pack.experts[i].p_hit / mass : 1.f / width;
                    priority[i] = topk * (hits[i] + weight * prior) / (total + weight);
                }
            }
            pack.peer_priority.swap(priority);
            std::fprintf(stderr, "[ncx] peer history: applied\n");
        }
        for (auto& h : hits) h /= 2;
    }

    void observe_routes(int base, const int32_t* ids, int count) {
        if (hits.empty() || read_only) return;
        for (int i = 0; i < count; ++i) {
            auto& h = hits[base + ids[i]];
            if (h == 8192) for (auto& v : hits) v /= 2;
            ++h;
        }
        pending += count;
    }

    bool load(const std::string& model, uint64_t bytes, unsigned profile, size_t count,
              unsigned long pid, const char* prefix) {
        try {
            const char* root = std::getenv("NCX_RAM_HISTORY_DIR");
            if (!root) root = std::getenv("LOCALAPPDATA");
            if (!root || !*root) return false;
            std::error_code ec;
            const auto stamp = std::filesystem::last_write_time(model, ec);
            if (ec) return false;
            uint64_t key = 14695981039346656037ull;
            for (unsigned char c : model) key = (key ^ c) * 1099511628211ull;
            key ^= bytes ^ uint64_t(stamp.time_since_epoch().count());
            const auto dir = std::filesystem::path(root) / "Strata" / "expert-history";
            if (!dir.is_absolute()) return false;
            std::filesystem::create_directories(dir, ec);
            if (ec) return false;
            file = dir / (prefix + std::to_string(key) + "-" + std::to_string(profile) + ".bin");
            temp = file;
            temp += "." + std::to_string(pid) + ".tmp";
            hits.assign(count, 0);
            std::ifstream in(file, std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(hits.data()), count * sizeof(uint16_t))
                    || in.peek() != EOF || *std::max_element(hits.begin(), hits.end()) > 8192) {
                std::fill(hits.begin(), hits.end(), uint16_t{0});
                std::fprintf(stderr, "[ncx] %s history: learning\n", prefix[0] == 'v' ? "pageable" : "peer");
                return false;
            }
            return true;
        } catch (...) { hits.clear(); return false; }
    }

    void observe(int base, const std::vector<int>& misses) {
        if (hits.empty()) return;
        for (int e : misses) {
            auto& h = hits[base + e];
            if (h < 8192) ++h;
            ++pending;
        }
    }

    void checkpoint() {
        if (pending < 2048 || std::getenv("NCX_HISTORY_READ_ONLY")) return;
        pending = 0;
        try {
            std::ofstream out(temp, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(hits.data()), hits.size() * sizeof(uint16_t));
            out.close();
            std::error_code ec;
            if (out) std::filesystem::rename(temp, file, ec);
            if (!out || ec) std::filesystem::remove(temp, ec);
        } catch (...) { hits.clear(); }
    }

private:
    bool read_only = std::getenv("NCX_HISTORY_READ_ONLY") != nullptr;
    std::filesystem::path temp;
};
