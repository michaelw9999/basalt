// Shared staging preserves each row's original tile and reduction order.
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

constexpr int CROWS = 2 * VT;
static_assert(VT == kQsaCoopTile);
struct CoopMap {
    int cell[CROWS], page[CROWS];
    int kc[CROWS], vc[CROWS], ks[CROWS], vs[CROWS];
    int64_t row[CROWS];
};

__device__ __forceinline__ int32_t* cooperative_flags(const AttnArgs& a, int row) {
    return reinterpret_cast<int32_t*>(a.scratch + (size_t) (row + 1) * (size_t) a.stride - a.n_chunks);
}
template <bool FP4> struct CoopSmem {
    static constexpr int RAW = FP4 ? NV4_SROW : HD;
    alignas(16) unsigned char k[CROWS][RAW], v[CROWS][RAW];
    alignas(16) uint16_t ks[CROWS][NSC], vs[CROWS][NSC];
    alignas(16) __half tile[CROWS][VROW];
    CoopMap map[2];
};

__device__ __forceinline__ void cooperative_map(const AttnArgs& a, int first, int peer, int kvh,
                                                int entry, CoopMap& m) {
    const int t = threadIdx.x;
    if (t < CROWS) {
        const int r = t < VT ? first : peer;
        const int e = entry + t % VT;
        const int n = a.steps[r * kStepCount + kStepWidth];
        int cell = INT_MAX, page = -1;
        if (e < n) {
            cell = a.ids[(size_t) r * a.cap + e];
            if (cell >= 0 && cell < a.tab.slots[a.tab.rows[r].slot].max_cells)
                page = a.tab.slots[a.tab.rows[r].slot].page_table[cell / a.page_size];
        }
        m.cell[t] = cell;
        m.page[t] = page;
        m.row[t] = page >= 0 ? ((int64_t) page * a.n_kv_heads + kvh) * a.page_size + cell % a.page_size : -1;
    }
    __syncthreads();
    if (t < CROWS) {
        int match = t;
        if (t >= VT && m.page[t] >= 0) {
            int lo = 0, hi = VT;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (m.cell[mid] < m.cell[t]) lo = mid + 1;
                else hi = mid;
            }
            if (lo < VT && m.cell[lo] == m.cell[t]) match = lo;
        }
        const QsaCoopRow b = a.tab.coop[first];
        const int page_mul = a.tab.slots[a.tab.rows[first].slot].page_mul;
        const auto shared = [&](int cells) {
            return match != t && qsa_coop_cell(m.cell[t], m.cell[match], m.page[t], m.page[match],
                                              a.page_size, cells, page_mul);
        };
        m.kc[t] = shared(b.k_cells) ? match : t;
        m.vc[t] = shared(b.v_cells) ? match : t;
        m.ks[t] = shared(b.k_scale_cells) ? match : t;
        m.vs[t] = shared(b.v_scale_cells) ? match : t;
    }
    __syncthreads();
}

template <bool FP4>
__device__ __forceinline__ void cooperative_prepare_dev(const AttnArgs& a, int span, int first) {
    const int peer = cooperative_peer<FP4>(a, first);
    if (peer < 0) {
        if (threadIdx.x == 0) cooperative_flags(a, first)[span] = 0;
        return;
    }
    if (peer < first) return;
    __shared__ CoopMap m;
    __shared__ unsigned code_bytes, scale_bytes;
    if (threadIdx.x == 0) code_bytes = scale_bytes = 0;
    const int entry = span * VSPAN;
    const int n0 = a.steps[first * kStepCount + kStepWidth], n1 = a.steps[peer * kStepCount + kStepWidth];
    const int ntiles = max(0, min(VTPS, (max(n0, n1) - entry + VT - 1) / VT));
    constexpr unsigned BYTES = FP4 ? NV4_ROWB : HD;
    for (int i = 0; i < ntiles; ++i) {
        cooperative_map(a, first, peer, 0, entry + i * VT, m);
        const int t = threadIdx.x;
        unsigned codes = t < CROWS ? ((m.kc[t] != t) + (m.vc[t] != t)) * BYTES : 0;
        unsigned scales = 0;
        if constexpr (!FP4) if (t < CROWS) scales = ((m.ks[t] != t) + (m.vs[t] != t)) * NSC * sizeof(uint16_t);
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            codes += __shfl_down_sync(0xffffffffu, codes, offset);
            scales += __shfl_down_sync(0xffffffffu, scales, offset);
        }
        if ((t & 31) == 0) {
            atomicAdd(&code_bytes, codes);
            if constexpr (!FP4) atomicAdd(&scale_bytes, scales);
        }
        __syncthreads();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned entries = (unsigned) (max(0, min(VSPAN, n0 - entry)) + max(0, min(VSPAN, n1 - entry)));
        const bool use = qsa_coop_use(code_bytes, scale_bytes, entries, BYTES, (unsigned) a.n_kv_heads);
        cooperative_flags(a, first)[span] = use;
        cooperative_flags(a, peer)[span] = use;
    }
}

template <bool FP4>
__global__ void __launch_bounds__(128) cooperative_prepare(AttnArgs a) {
    pdl_launch_dependents();
    pdl_wait();
    cooperative_prepare_dev<FP4>(a, blockIdx.x, blockIdx.z);
}

template <bool FP4>
__device__ __forceinline__ int cooperative_expanded(const CoopMap& m, int entry, bool key) {
    const int code = key ? m.kc[entry] : m.vc[entry];
    if constexpr (FP4) return code;
    const int scale = key ? m.ks[entry] : m.vs[entry];
    return code == scale ? code : entry;
}

template <bool FP4>
__device__ __forceinline__ void cooperative_stage(const AttnArgs& a, int first, int peer,
                                                  const CoopMap& m, CoopSmem<FP4>& sm, bool key) {
    constexpr int BYTES = FP4 ? NV4_ROWB : HD;
    constexpr int PIECES = BYTES / 16;
    const int* codes = key ? m.kc : m.vc;
    const int* scales = key ? m.ks : m.vs;
    auto* dst = key ? sm.k : sm.v;
    auto* ds = key ? sm.ks : sm.vs;
    for (int j = threadIdx.x; j < CROWS * PIECES; j += blockDim.x) {
        const int c = j / PIECES, off = j % PIECES;
        if (codes[c] != c) continue;
        const int r = c < VT ? first : peer;
        const QsaSegSlot& sl = a.tab.slots[a.tab.rows[r].slot];
        const unsigned char* src;
        if constexpr (FP4) src = key ? sl.k_q4 : sl.v_q4;
        else src = reinterpret_cast<const unsigned char*>(key ? sl.k_q : sl.v_q);
        if (m.row[c] >= 0) cp_async16(&dst[c][off * 16], src + m.row[c] * BYTES + off * 16);
        else *reinterpret_cast<uint4*>(&dst[c][off * 16]) = make_uint4(0, 0, 0, 0);
    }
    if constexpr (!FP4) {
        const int c = threadIdx.x;
        if (c < CROWS && scales[c] == c) {
            const int r = c < VT ? first : peer;
            const QsaSegSlot& sl = a.tab.slots[a.tab.rows[r].slot];
            const uint16_t* src = key ? sl.k_scale : sl.v_scale;
            if (m.row[c] >= 0) cp_async8(&ds[c][0], src + m.row[c] * NSC);
            else *reinterpret_cast<uint2*>(&ds[c][0]) = make_uint2(0, 0);
        }
    }
}

template <bool FP4>
__device__ __forceinline__ void cooperative_expand(const CoopMap& m, CoopSmem<FP4>& sm, bool key) {
    constexpr int PART = FP4 ? 32 : 8;
    const int* codes = key ? m.kc : m.vc;
    const int* scales = key ? m.ks : m.vs;
    const auto* raw = key ? sm.k : sm.v;
    const auto* sc = key ? sm.ks : sm.vs;
    for (int j = threadIdx.x; j < CROWS * (HD / PART); j += blockDim.x) {
        const int c = j / (HD / PART), part = j % (HD / PART);
        if (cooperative_expanded<FP4>(m, c, key) != c) continue;
        if constexpr (FP4) nv4_expand_block(raw[codes[c]], part, &sm.tile[c][part * 32]);
        else {
            const uint2 packed = *reinterpret_cast<const uint2*>(&raw[codes[c]][part * 8]);
            *reinterpret_cast<uint4*>(&sm.tile[c][part * 8]) =
                v_expand8(packed, __ushort_as_half(sc[scales[c]][part * 8 / KV_Q8_GROUP]));
        }
    }
}

template <bool FP4>
__device__ __forceinline__ void verify_attn_cooperative_dev(const AttnArgs& a, int span, int kvh, int first) {
    if (!cooperative_flags(a, first)[span]) return;
    const int peer = cooperative_peer<FP4>(a, first);
    if (peer < first) return;
    const int n0 = a.steps[first * kStepCount + kStepWidth], n1 = a.steps[peer * kStepCount + kStepWidth];
    const int entry = span * VSPAN, max_ids = max(n0, n1);
    if (entry >= max_ids) return;
    const int ntiles = min(VTPS, (max_ids - entry + VT - 1) / VT);
    extern __shared__ __align__(16) unsigned char raw[];
    auto& sm = *reinterpret_cast<CoopSmem<FP4>*>(raw);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = warp >> 1, w = warp & 1;
    const int row = g ? peer : first;
    const int own_width = g ? n1 : n0;
    VerifyRow calc;
    calc.init(a, row, kvh, lane);
    cooperative_map(a, first, peer, kvh, entry, sm.map[0]);
    cooperative_stage(a, first, peer, sm.map[0], sm, true);
    cp_async_commit();
    cooperative_stage(a, first, peer, sm.map[0], sm, false);
    cp_async_commit();
    for (int i = 0; i < ntiles; ++i) {
        const CoopMap& m = sm.map[i & 1];
        cp_async_wait<1>();
        __syncthreads();
        cooperative_expand(m, sm, true);
        __syncthreads();
        const bool more = i + 1 < ntiles;
        if (more) {
            cooperative_map(a, first, peer, kvh, entry + (i + 1) * VT, sm.map[(i + 1) & 1]);
            cooperative_stage(a, first, peer, sm.map[(i + 1) & 1], sm, true);
            cp_async_commit();
        }
        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        const int c = g * VT + w * 16 + (lane >> 2);
        const auto key_map = [&](int e) { return cooperative_expanded<FP4>(m, g * VT + e, true); };
        if (entry + i * VT < own_width)
            calc.key(&sm.tile[0][0], key_map, w, lane, m.row[c] >= 0, m.row[c + 8] >= 0, pb, al);
        if (more) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();
        cooperative_expand(m, sm, false);
        __syncthreads();
        if (more) {
            cooperative_stage(a, first, peer, sm.map[(i + 1) & 1], sm, false);
            cp_async_commit();
        }
        const auto value_map = [&](int e) { return cooperative_expanded<FP4>(m, g * VT + e, false); };
        if (entry + i * VT < own_width) calc.value(&sm.tile[0][0], value_map, w, lane, pb, al);
    }
    calc.finish(a, row, kvh, span, g, w, lane, entry < own_width, *reinterpret_cast<VCombine<2>*>(raw));
}

template <bool FP4>
__global__ void __launch_bounds__(128) verify_attn_cooperative(AttnArgs a) {
    pdl_launch_dependents();
    pdl_wait();
    if constexpr (G == 8) verify_attn_cooperative_dev<FP4>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}
