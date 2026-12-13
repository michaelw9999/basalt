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

// An analytical work floor: saved payload must cover bounded metadata traffic.
QSA_COOP_HD inline bool qsa_coop_use(uint32_t code_bytes, uint32_t scale_bytes, uint32_t entries,
                                   uint32_t row_bytes, uint32_t heads) {
    if (row_bytes == 0 || heads == 0 || entries == 0 || entries > 2 * kQsaCoopSpan) return false;
    const uint64_t minimum = static_cast<uint64_t>(kQsaCoopTile) * row_bytes;
    // Preparation once and maps per KV head: ids/pages, maps and bounded searches.
    const uint64_t passes = static_cast<uint64_t>(heads) + 1;
    const uint64_t flags = (static_cast<uint64_t>(heads) * 4 + 2) * sizeof(int32_t);
    const uint64_t metadata = static_cast<uint64_t>(entries) * passes * (8 + 32 + 6 * 4) + flags;
    return code_bytes >= minimum && static_cast<uint64_t>(code_bytes) + scale_bytes > metadata / heads;
}

}  // namespace basalt::kernels

#undef QSA_COOP_HD
