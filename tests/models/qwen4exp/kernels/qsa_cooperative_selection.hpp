#pragma once

#include <algorithm>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace qsa_cooperative {

inline std::vector<int> selection_cells(int pos, int width, int kind, int slot, std::mt19937& random) {
    std::vector<int> selected;
    if (width == pos + 1) {
        selected.resize(width);
        std::iota(selected.begin(), selected.end(), 0);
    } else {
        std::set<int> chosen;
        const int blocks = (pos + 1) / 4;
        const int first = kind == 4 && slot % 2 ? std::min(513, blocks - 513) : 0;
        for (int b = 0; b < (kind == 0 || kind == 4 ? 512 : 256); ++b) chosen.insert(first + b);
        while (chosen.size() < 512) chosen.insert((int) (random() % blocks));
        for (int b : chosen) for (int c = 0; c < 4; ++c) selected.push_back(b * 4 + c);
        for (int cell = blocks * 4; cell <= pos; ++cell) selected.push_back(cell);
        int extra = kind == 4 ? first + 512 : 0;
        while (chosen.count(extra)) ++extra;
        for (int c = 0; (int) selected.size() < width; ++c) selected.push_back(extra * 4 + c);
        std::sort(selected.begin(), selected.end());
    }
    if (kind == 2) std::shuffle(selected.begin(), selected.end(), random);
    if (kind == 3 && width > 3) selected[2] = selected[1];
    return selected;
}

}  // namespace qsa_cooperative
