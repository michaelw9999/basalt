#pragma once

#include "basalt/models/qwen4exp/kernels/qsa_coop.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::core::verify_detail {

struct SharedPrefixBounds {
    int32_t k_cells = 0, v_cells = 0, k_scale_cells = 0, v_scale_cells = 0, index_blocks = 0;
};

struct CooperativeRow {
    int slot = -1;
    int step = 0;
    int64_t prefix = 0;   // every position this window may write is outside the certificate
};

enum CooperativeKind : unsigned { CooperateAttention = 1, CooperateIndexer = 2 };

// Pairs existing rows without changing their order, their draft budget or their admission time.
// The bounds matrix is indexed by slot, not by row, and certifies equal physical offsets.
inline unsigned plan_cooperative_rows(const CooperativeRow* rows, int count, int slots,
                                      const SharedPrefixBounds* bounds, int index_block,
                                      bool attention, bool indexer, basalt::kernels::QsaCoopRow* out) {
    using basalt::kernels::QsaCoopRow;
    if (count <= 0 || out == nullptr) return 0;
    std::fill_n(out, count, QsaCoopRow{});
    if (rows == nullptr || bounds == nullptr || slots <= 0 || index_block <= 0) return 0;
    for (int r = 0; r < count; ++r)
        if (rows[r].slot < 0 || rows[r].slot >= slots || rows[r].step < 0 || rows[r].prefix < 0) return 0;
    const auto between = [&](int a, int b) {
        const auto& x = rows[a];
        const auto& y = rows[b];
        const int64_t prefix = std::min<int64_t>({x.prefix, y.prefix, INT32_MAX});
        SharedPrefixBounds p = bounds[(size_t) x.slot * (size_t) slots + (size_t) y.slot];
        const auto& reverse = bounds[(size_t) y.slot * (size_t) slots + (size_t) x.slot];
        p.k_cells = std::min(p.k_cells, reverse.k_cells);
        p.v_cells = std::min(p.v_cells, reverse.v_cells);
        p.k_scale_cells = std::min(p.k_scale_cells, reverse.k_scale_cells);
        p.v_scale_cells = std::min(p.v_scale_cells, reverse.v_scale_cells);
        p.index_blocks = std::min(p.index_blocks, reverse.index_blocks);
        p.k_cells = (int32_t) std::clamp<int64_t>(p.k_cells, 0, prefix);
        p.v_cells = (int32_t) std::clamp<int64_t>(p.v_cells, 0, prefix);
        p.k_scale_cells = (int32_t) std::clamp<int64_t>(p.k_scale_cells, 0, prefix);
        p.v_scale_cells = (int32_t) std::clamp<int64_t>(p.v_scale_cells, 0, prefix);
        p.index_blocks = (int32_t) std::clamp<int64_t>(p.index_blocks, 0, prefix / index_block);
        return p;
    };
    unsigned kinds = 0;
    if (attention) {
        for (int a = 0; a < count; ++a) {
            if (out[a].peer >= 0) continue;
            int best = -1, longest = basalt::kernels::kQsaCoopTile - 1;
            SharedPrefixBounds chosen;
            for (int b = a + 1; b < count; ++b) {
                if (out[b].peer >= 0 || rows[a].slot == rows[b].slot || rows[a].step != rows[b].step) continue;
                const auto p = between(a, b);
                const int n = std::min(p.k_cells, p.v_cells);
                if (n > longest) { best = b; longest = n; chosen = p; }
            }
            if (best < 0) continue;
            QsaCoopRow p;
            p.k_cells = chosen.k_cells;
            p.v_cells = chosen.v_cells;
            p.k_scale_cells = chosen.k_scale_cells;
            p.v_scale_cells = chosen.v_scale_cells;
            p.peer = best;
            out[a] = p;
            p.peer = a;
            out[best] = p;
            kinds |= CooperateAttention;
        }
    }
    if (indexer) {
        bool cross_session = false;
        for (int a = 0; a < count && !cross_session; ++a)
            for (int b = a + 1; b < count; ++b)
                if (rows[a].slot != rows[b].slot && between(a, b).index_blocks > 0) {
                    cross_session = true;
                    break;
                }
        if (cross_session) {
            for (int b = 0; b < count; ++b) {
                int best = -1, longest = 0;
                for (int a = 0; a < b; ++a) {
                    if (out[a].index_row >= 0 && out[a].index_row != a) continue;
                    const int blocks = rows[a].slot == rows[b].slot
                        ? (int) (std::min<int64_t>({rows[a].prefix, rows[b].prefix, INT32_MAX}) / index_block)
                        : between(a, b).index_blocks;
                    if (blocks > longest) { best = a; longest = blocks; }
                }
                if (best < 0) continue;
                out[best].index_row = best;
                out[best].index_blocks = std::max(out[best].index_blocks, longest);
                out[b].index_row = best;
                out[b].index_blocks = longest;
            }
            kinds |= CooperateIndexer;
        }
    }
    return kinds;
}

}  // namespace basalt::core::verify_detail
