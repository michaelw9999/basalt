// Identical-span sparse cooperative eligibility on the ordinary staging buffer.
template <bool FP4>
__device__ __forceinline__ int cooperative_peer(const AttnArgs& a, int row) {
    if (!a.tab.coop || row < 0 || row >= a.tab.n_rows) return -1;
    const QsaCoopRow x = a.tab.coop[row];
    const int peer = x.peer;
    const int count = min(a.tab.n_rows, a.n_rows);
    if (peer < 0 || peer >= count || peer == row ||
        !qsa_coop_pair(x, a.tab.coop[peer], row, peer, count)) return -1;
    const int own_slot = a.tab.rows[row].slot, peer_slot = a.tab.rows[peer].slot;
    if (own_slot < 0 || peer_slot < 0 || own_slot == peer_slot) return -1;
    const QsaSegSlot& own = a.tab.slots[own_slot];
    const QsaSegSlot& other = a.tab.slots[peer_slot];
    if (own.map.ctl || other.map.ctl || !own.page_table || !other.page_table ||
        own.page_mul <= 0 || own.page_mul != other.page_mul) return -1;
    const int extent = min(own.max_cells, other.max_cells);
    if (x.k_cells > extent || x.v_cells > extent || x.k_scale_cells > extent || x.v_scale_cells > extent) return -1;
    if constexpr (FP4) {
        if (!own.kv_fp4 || !other.kv_fp4 || !own.k_q4 || !own.v_q4 || !other.k_q4 || !other.v_q4) return -1;
    } else {
        if (!own.k_q || !own.v_q || !own.k_scale || !own.v_scale ||
            !other.k_q || !other.v_q || !other.k_scale || !other.v_scale) return -1;
    }
    return peer;
}

__device__ __forceinline__ int32_t* cooperative_flags(const AttnArgs& a, int row) {
    return reinterpret_cast<int32_t*>(a.scratch + (size_t) (row + 1) * (size_t) a.stride - a.n_chunks);
}

// Uniform across both 128-thread peer CTAs without inter-CTA communication: cooperates only when both rows
// are sparse (< kStepNKv), cover the entire VSPAN entries of this span within cap and physical certificates,
// and select identical logical cells backed by identical certified physical pages at every aligned ordinal.
template <bool FP4>
__device__ __forceinline__ bool cooperative_span_match(const AttnArgs& a, int z, int peer, int span) {
    static_assert(VSPAN == 128, "cooperative_span_match assumes one entry per thread in 128-thread CTA");
    const int e0 = span * VSPAN;
    bool ok = false;
    if (peer >= 0 && peer != z && e0 + VSPAN <= a.cap) {
        const int r0 = min(z, peer), r1 = max(z, peer);
        const int32_t* st0 = a.steps + (size_t) r0 * kStepCount;
        const int32_t* st1 = a.steps + (size_t) r1 * kStepCount;
        const int nkv0 = __ldg(st0 + kStepNKv), w0 = __ldg(st0 + kStepWidth);
        const int nkv1 = __ldg(st1 + kStepNKv), w1 = __ldg(st1 + kStepWidth);
        const QsaCoopRow cx = a.tab.coop[r0];
        const int lim = qsa_coop_span_limit(cx, FP4);
        const QsaSegSlot& s0 = a.tab.slots[a.tab.rows[r0].slot];
        const QsaSegSlot& s1 = a.tab.slots[a.tab.rows[r1].slot];
        const int max_c = min(lim, min(s0.max_cells, s1.max_cells));
        if (w0 < nkv0 && w1 < nkv1 && e0 + VSPAN <= w0 && e0 + VSPAN <= w1 && max_c > 0 && a.page_size > 0) {
            const int c0 = __ldg(a.ids + (size_t) r0 * a.cap + e0 + threadIdx.x);
            const int c1 = __ldg(a.ids + (size_t) r1 * a.cap + e0 + threadIdx.x);
            if (c0 >= 0 && c0 < max_c && c0 == c1) {
                const int p0 = s0.page_table[c0 / a.page_size];
                const int p1 = s1.page_table[c0 / a.page_size];
                ok = qsa_coop_cell(c0, c1, p0, p1, a.page_size, max_c, s0.page_mul);
            }
        }
    }
    return __syncthreads_and(ok);
}
