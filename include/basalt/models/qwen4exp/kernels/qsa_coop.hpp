#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define QSA_COOP_HD __host__ __device__
#else
#define QSA_COOP_HD
#endif

namespace basalt::kernels {

inline constexpr int kQsaCoopTile = 32;
inline constexpr int kQsaCoopSpan = 128;

// Bounds describe shared physical offsets, independently for codes and scales.
struct QsaCoopRow {
    int32_t peer = -1;
    int32_t k_cells = 0, v_cells = 0;
    int32_t k_scale_cells = 0, v_scale_cells = 0;
    int32_t index_row = -1, index_blocks = 0;
};

QSA_COOP_HD inline bool qsa_coop_pair(const QsaCoopRow& a, const QsaCoopRow& b,
                                    int row, int peer, int count) {
    return row >= 0 && row < count && peer >= 0 && peer < count && peer != row &&
           a.peer == peer && b.peer == row && a.k_cells >= 0 && a.v_cells >= 0 &&
           a.k_scale_cells >= 0 && a.v_scale_cells >= 0 && (a.k_cells > 0 || a.v_cells > 0) &&
           a.k_cells == b.k_cells && a.v_cells == b.v_cells &&
           a.k_scale_cells == b.k_scale_cells && a.v_scale_cells == b.v_scale_cells;
}

// The prefix bounds certify resident pages at their fixed logical offsets.
QSA_COOP_HD inline bool qsa_coop_cell(int cell, int other_cell, int page, int other_page,
                                    int page_size, int cells, int page_mul = 1) {
    return cell >= 0 && cell == other_cell && cell < cells && page >= 0 && page == other_page &&
           page_size > 0 && page_mul > 0 && static_cast<int64_t>(cell / page_size) * page_mul == page;
}

// Certified logical cell prefix covering both K/V codes and (for INT8) scales.
QSA_COOP_HD inline int32_t qsa_coop_span_limit(const QsaCoopRow& a, bool fp4) {
    const int32_t codes = a.k_cells < a.v_cells ? a.k_cells : a.v_cells;
    if (codes <= 0) return 0;
    if (fp4) return codes;
    const int32_t scales = a.k_scale_cells < a.v_scale_cells ? a.k_scale_cells : a.v_scale_cells;
    const int32_t lim = codes < scales ? codes : scales;
    return lim > 0 ? lim : 0;
}

}  // namespace basalt::kernels

#undef QSA_COOP_HD
