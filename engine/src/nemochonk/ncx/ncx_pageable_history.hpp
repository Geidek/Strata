// Optional peer-pool history. Only aggregate CPU misses leave the process.
// The file influences pageable copies only, never GPU placement or routing.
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
        try {
            const char* root = std::getenv("NCX_RAM_HISTORY_DIR");
            if (!root) root = std::getenv("LOCALAPPDATA");
            if (!root || !*root) return;
            std::error_code ec;
            const auto stamp = std::filesystem::last_write_time(model, ec);
            if (ec) return;
            uint64_t key = 14695981039346656037ull;
            for (unsigned char c : model) key = (key ^ c) * 1099511628211ull;
            key ^= bytes ^ uint64_t(stamp.time_since_epoch().count());
            const auto dir = std::filesystem::path(root) / "Strata" / "expert-history";
            if (!dir.is_absolute()) return;
            std::filesystem::create_directories(dir, ec);
            if (ec) return;
            file = dir / ("v1-" + std::to_string(key) + "-" + std::to_string(profile) + ".bin");
            temp = file;
            temp += "." + std::to_string(pid) + ".tmp";
            hits.assign(count, 0);
            std::ifstream in(file, std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(hits.data()), count * sizeof(uint16_t))
                    || in.peek() != EOF || *std::max_element(hits.begin(), hits.end()) > 8192) {
                std::fill(hits.begin(), hits.end(), uint16_t{0});
                std::fprintf(stderr, "[ncx] pageable history: learning\n");
                return;
            }
            // Stable ties retain the pack prior. Leave GPU copies at the tail.
            std::stable_sort(order.begin(), order.begin() + nonresident,
                             [&](int a, int b) { return hits[a] > hits[b]; });
            for (auto& h : hits) h /= 2;
            std::fprintf(stderr, "[ncx] pageable history: loaded\n");
        } catch (...) { hits.clear(); }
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
    std::filesystem::path temp;
};
