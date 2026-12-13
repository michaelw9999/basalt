// src/models/qwen4exp/kernels/qsa_dec_attn_body_verify.inc - the verify and batch rows on tensor cores of
// qsa_dec_attn_body.inc: included by it once per shape (Q4_NS, Q4_SHAPE), after the chunk and merge part.
namespace Q4_NS {
namespace {

// ---- verify and batch rows of an INT8 cache on tensor cores (8 query heads per KV head), after NInfer's sparse_gqa compact
// kernel (src/ops/softmax_attention/qsa/sparse_gqa/compact.cuh and cache.cuh, Apache-2.0): the query heads are the MMA's
// eight columns, K . Q^T and V^T . P in fp16 with fp32 accumulation, the INT8 codes expanded to fp16 in shared memory.
// A row's arithmetic is fixed by the row alone: its selection's entries split into spans of VSPAN, a span runs as VT-entry
// tiles with the softmax online, two warps each take 16 entries of every tile, and their two partials combine into the
// span's chunk of the merge.  A block takes up to RP rows of one sequence when all of them select their whole prefix (then they read the same
// cells and share the staged tile), else one row.  So a row's bits depend neither on the window's width nor on its neighbours.
constexpr int VT = 32;               // entries per tile
constexpr int VSPAN = kQsaCoopSpan;   // entries per span
constexpr int VTPS = VSPAN / VT;     // tiles per span
constexpr int VROW = HD + 8;         // fp16 tile row in halves (528 B): eight ldmatrix rows land in distinct banks
int v_spans(int64_t cap) { return (int) ((cap + VSPAN - 1) / VSPAN); }

constexpr int NV4_ROWB = (HD / QK4_0) * (int) sizeof(block_q4_0);   // one NVFP4 row: 8 blocks of 18 bytes
// a staged NVFP4 row's stride in shared memory: 40 words, so the four rows a warp expands start 8 banks apart and the
// 32 blocks' words of one load land in 32 distinct banks
constexpr int NV4_SROW = 160;

// NVFP4: dims [0, 32) of block b of a staged raw row (`row`: 8 blocks of two E4M3 scales then 16 code bytes, byte j =
// dim j in its low nibble and dim 16 + j in its high one) decoded once to FP16 at `out`: E2M1 value x its group's E4M3
// scale. The block's 18 bytes are read as the five aligned words around them (an odd block starts 2 bytes into a word).
__device__ __forceinline__ void nv4_expand_block(const unsigned char* row, int b, __half* out) {
    const int off = 18 * b, o = off & 3;
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(row + (off - o));
    uint32_t w[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) w[i] = wp[i];
    const __half2 sp = nv4_scale_pair(o ? (w[0] >> 16) : (w[0] & 0xffffu));   // {s_2b, s_2b + 1}
    const __half2 sc[2] = {__low2half2(sp), __high2half2(sp)};
    unsigned v[2][8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint32_t d[4];
        e2m1x8_f16x2(__funnelshift_rc(w[k], w[k + 1], 16 + 8 * o), d);   // code bytes 4 k .. 4 k + 3
#pragma unroll
        for (int h = 0; h < 2; ++h) {   // h = 0: the low nibbles (dims 4 k ..), 1: the high ones (dims 16 + 4 k ..)
            const uint32_t sel = h == 0 ? 0x5410u : 0x7632u;
            const uint32_t p0 = __byte_perm(d[0], d[1], sel), p1 = __byte_perm(d[2], d[3], sel);
            const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&p0), sc[h]);
            const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&p1), sc[h]);
            v[h][2 * k] = *reinterpret_cast<const unsigned*>(&v0);
            v[h][2 * k + 1] = *reinterpret_cast<const unsigned*>(&v1);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int c = 0; c < 2; ++c)
            *reinterpret_cast<uint4*>(out + h * 16 + c * 8) = make_uint4(v[h][4 * c], v[h][4 * c + 1], v[h][4 * c + 2], v[h][4 * c + 3]);
}

// STG tiles' INT8 codes in flight, one fp16 tile (K, then V)
template <int STG> struct VSmem {
    alignas(16) int8_t kc[STG][VT][HD];
    alignas(16) int8_t vc[STG][VT][HD];
    alignas(16) uint16_t ks[STG][VT][NSC];
    alignas(16) uint16_t vs[STG][VT][NSC];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];                  // pool row of each entry of the span, -1 masked
};
// NVFP4: STG tiles' raw rows in flight (NV4_SROW apart), one fp16 tile. The smaller staging leaves room for one more
// block on an SM than the INT8 layout does.
template <int STG> struct VSmem4 {
    alignas(16) unsigned char kr[STG][VT * NV4_SROW];
    alignas(16) unsigned char vr[STG][VT * NV4_SROW];
    alignas(16) __half tile[VT][VROW];
    int row[VSPAN];
};
template <int STG, bool FP4> using VSmemOf = std::conditional_t<FP4, VSmem4<STG>, VSmem<STG>>;
__device__ __forceinline__ void v_wait(int pending) {   // cp.async groups still allowed in flight
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const unsigned s = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
}
__device__ __forceinline__ float v_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// eight INT8 codes times their fp16 group scale, as eight fp16 (NInfer's sparse_gqa_expand): offset-binary bytes become
// the exact halves 1024 + (code + 128), minus 1152 the code, then one rounding of the product
__device__ __forceinline__ uint4 v_expand8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// The two warps' partials of a row combined, warp 1's into warp 0's (aliases the tiles once they are read).
template <int RP> struct VCombine {
    float acc[RP][G][HD];
    float m[RP][G], l[RP][G];
};

#include "qsa_verify_row.inc"
#include "qsa_verify_coop.inc"

// RP rows a block, NW warps (two a row, the rest only stage and expand), STG tiles staged ahead
// FP4: the pools are NVFP4 rows (rotated K/V, q arrives rotated): the raw 144-byte rows are staged into the int8 slots
// and each 32-value block is decoded once to the fp16 tile (E2M1 value x E4M3 scale per 16, exact in fp16)
template <int RP, int NW, int STG, bool SEG, bool FP4, bool COOP>
__device__ __forceinline__ void verify_attn_dev(AttnArgs a, int span, int kvh, int z) {
    if constexpr (G == 8) {
        using Sm = VSmemOf<STG, FP4>;
        static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(Sm) && STG <= 4, "verify_attn: shape");
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Sm& sm = *reinterpret_cast<Sm*>(smem_raw);
        constexpr int NT = 32 * NW;
        pdl_launch_dependents();
        pdl_wait();
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2;
        const int64_t payload = (int64_t) a.n_chunks * a.n_kv_heads * G * (HD + 2);
        const bool write_flag = COOP && kvh == 0 && t == 0 && (a.stride - payload >= a.n_chunks);
        const auto set_diag = [&](int v) {
            if (write_flag) cooperative_flags(a, z)[span] = v;
        };
        int first = 0, len = a.n_rows;
        if constexpr (SEG) {
            const QsaSeg rw = a.tab.rows[z];
            if (rw.slot < 0) { set_diag(0); return; }
            first = rw.first;
            len = rw.len;
        }
        bool same_span = false;
        int peer = -1;
        if constexpr (COOP && SEG && G == 8 && RP == 2 && NW == 4) {
            peer = cooperative_peer<FP4>(a, z);
            same_span = cooperative_span_match<FP4>(a, z, peer, span);
            set_diag(same_span ? 1 : 0);
            if (same_span && peer < z) return;
        }
        int r0 = z, nr = 1, max_ids = 0;
        bool all_prefix = false;
        if (same_span) {
            nr = 2;
            max_ids = span * VSPAN + VSPAN;
        } else {
            // the packet of RP rows z falls in; it runs as one block when every row selects its whole prefix
            const int leader = first + (z - first) / RP * RP;
            const int pend = min(leader + RP, first + len);
            all_prefix = true;
            for (int r = leader; r < pend; ++r) {
                const int32_t* st = a.steps + (size_t) r * kStepCount;
                const int w = __ldg(st + kStepWidth);
                all_prefix = all_prefix && w == __ldg(st + kStepNKv);
                max_ids = max(max_ids, w);
            }
            r0 = leader;
            nr = pend - leader;
            if (!all_prefix) {
                r0 = z;
                nr = 1;
                max_ids = __ldg(a.steps + (size_t) z * kStepCount + kStepWidth);
            } else if (z != leader) {
                return;
            }
        }
        const int e0 = span * VSPAN;
        if (e0 >= max_ids) return;   // the merge reads only the spans a row's width reaches
        const int ntiles = min(VTPS, (max_ids - e0 + VT - 1) / VT);
        const QsaAttnPools pools = SEG ? a.tab.slots[a.tab.rows[z].slot].pools() : a.p;
        const int32_t* ids = a.ids + (size_t) r0 * a.cap;
        const int g = warp >> 1, w = warp & 1;   // this warp's row of the packet and its 16 entries of each tile
        const bool live = g < nr && g < RP;
        const int row = same_span ? (g ? peer : z) : (r0 + (live ? g : 0));
        const int n_ids = __ldg(a.steps + (size_t) row * kStepCount + kStepWidth);
        // the query heads as the B operand (dimensions x heads), fp16
        VerifyRow calc;
        calc.init(a, row, kvh, lane);
        for (int j = t; j < ntiles * VT; j += NT) {
            const int e = e0 + j;
            int r = -1;
            if (e < max_ids) {
                const int cell = all_prefix ? e : __ldg(ids + e);
                const int page = pools.page_table[cell / a.page_size];
                if (page >= 0) r = (page * a.n_kv_heads + kvh) * a.page_size + (cell % a.page_size);
            }
            sm.row[j] = r;
        }
        auto stage = [&](int i, bool key) {
            const int* rr = sm.row + i * VT;
            if constexpr (FP4) {
                const uint8_t* src4 = key ? pools.k_q4 : pools.v_q4;
                unsigned char* d4 = key ? sm.kr[i % STG] : sm.vr[i % STG];   // rows NV4_SROW apart
                constexpr int PIECES = NV4_ROWB / 16;
                for (int j = t; j < VT * PIECES; j += NT) {
                    const int c = j / PIECES, o = j % PIECES;
                    const long long r = rr[c];
                    if (r >= 0) cp_async16(d4 + c * NV4_SROW + o * 16, src4 + r * NV4_ROWB + o * 16);
                    else *reinterpret_cast<uint4*>(d4 + c * NV4_SROW + o * 16) = make_uint4(0, 0, 0, 0);
                }
            } else {
                int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
                uint16_t(*dsc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
                const int8_t* src = key ? pools.k_q : pools.v_q;
                const uint16_t* ssc = key ? pools.k_scale : pools.v_scale;
                for (int j = t; j < VT * (HD / 16); j += NT) {
                    const int c = j / (HD / 16), o = j % (HD / 16);
                    const long long r = rr[c];
                    if (r >= 0) cp_async16(&dst[c][o * 16], src + r * HD + o * 16);
                    else *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
                for (int c = t; c < VT; c += NT) {
                    const long long r = rr[c];
                    if (r >= 0) cp_async8(&dsc[c][0], ssc + r * NSC);
                    else *reinterpret_cast<uint2*>(&dsc[c][0]) = make_uint2(0, 0);
                }
            }
        };
        auto expand = [&](int i, bool key) {
            if constexpr (FP4) {
                const unsigned char* s4 = key ? sm.kr[i % STG] : sm.vr[i % STG];
                for (int j = t; j < VT * (HD / 32); j += NT) {
                    const int c = j / (HD / 32), b = j % (HD / 32);
                    nv4_expand_block(s4 + c * NV4_SROW, b, &sm.tile[c][b * 32]);
                }
            } else {
                const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
                const uint16_t(*sc)[NSC] = key ? sm.ks[i % STG] : sm.vs[i % STG];
                for (int j = t; j < VT * (HD / 8); j += NT) {
                    const int c = j / (HD / 8), o = j % (HD / 8);
                    const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                    *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                        v_expand8(packed, __ushort_as_half(sc[c][o * 8 / KV_Q8_GROUP]));
                }
            }
        };
        __syncthreads();   // the span's rows
        // commit groups K0 V0 K1 V1 ...: tile j's K is group 2 j, its V group 2 j + 1
        const int pro = min(STG, ntiles);
        for (int j = 0; j < pro; ++j) {
            stage(j, true);
            cp_async_commit();
            stage(j, false);
            cp_async_commit();
        }
#pragma unroll 1
        for (int i = 0; i < ntiles; ++i) {
            const int issued = 2 * min(ntiles, STG + i);
            v_wait(issued - (2 * i + 1));
            __syncthreads();
            expand(i, true);
            __syncthreads();
            const bool more = i + STG < ntiles;
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
            uint32_t pb[2] = {0u, 0u};
            float al[2] = {1.0f, 1.0f};
            if (live) {
                const int eb = e0 + i * VT + w * 16 + gid;
                const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
                const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
                calc.key(&sm.tile[0][0], [](int entry) { return entry; }, w, lane, v0, v1, pb, al);
            }
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();   // the K tile read, V's codes here
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
            if (live) {
                calc.value(&sm.tile[0][0], [](int entry) { return entry; }, w, lane, pb, al);
            }
        }
        VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
        calc.finish(a, row, kvh, span, g, w, lane, live, cb);
    }
}

template <int RP, int NW, int STG, bool SEG, bool FP4 = false, bool COOP = false>
__global__ void __launch_bounds__(32 * NW) verify_attn(AttnArgs a) {
    verify_attn_dev<RP, NW, STG, SEG, FP4, COOP>(a, blockIdx.x, blockIdx.y, blockIdx.z);
}

// One query head of one row: verify_attn's chunks (one a span) in ascending order, in the log2 domain.
__global__ void __launch_bounds__(THREADS) verify_attn_merge(AttnArgs a) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[WARPS];
    pdl_launch_dependents();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
    const int n_ids = __ldg(a.steps + (size_t) qi * kStepCount + kStepWidth);
    const int nc = min(a.n_chunks, (n_ids + VSPAN - 1) / VSPAN);
    const int kvh = h / G, hl = h % G;
    float mx = -INFINITY;
    for (int c = d; c < nc; c += THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl], l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }
    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = j < nc ? pa[(size_t) j * cs] : 0.0f;
    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < WARPS; ++w) M = fmaxf(M, s_red[w]);
    for (int c = d; c < nc; c += THREADS) s_w[c] = s_l[c] > 0.0f ? v_ex2(s_w[c] - M) : 0.0f;
    __syncthreads();
    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }
    const int n_head = a.n_kv_heads * G;
    float o = L > 0.0f ? acc / L : 0.0f;
    if (a.rot) {   // rotated pools: the merged head is in the rotated domain, turned back as attn_merge_dev does
        // (the same butterflies: each warp its 32 elements' lane bits, then each thread the high bits of its column)
        __shared__ float xs[HD];
        const int lane = d & 31;
        xs[d] = basalt::kernels::fwht256_lane_bits(o, lane, 0.0625f);
        __syncthreads();
        float reg[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) reg[j] = xs[j * 32 + lane];
        basalt::kernels::fwht256_high_bits(reg);
        o = reg[d >> 5];
    }
    a.attn[((size_t) qi * n_head + h) * HD + d] = o;
    if (a.attn_gated != nullptr) {
        const float raw = a.q_full[((size_t) qi * n_head + h) * 2 * HD + HD + d];
        const float gv = gate_fast(o, raw);
        a.attn_gated[((size_t) qi * n_head + h) * HD + d] = gv;
        if (a.xq != nullptr) q8_1_store_fm(gv, static_cast<Q81Fm*>(a.xq), (((size_t) qi * n_head + h) * HD + d) / 32, d & 31);
    }
}


bool a16(const void* p) { return ((uintptr_t) p & 15) == 0; }
int kv_mode_of(const QsaAttnPools& p) {
    if (p.k_q4 != nullptr || p.v_q4 != nullptr)   // NVFP4 packed blocks, staged into the int8 rows
        return (p.k_q4 != nullptr && p.v_q4 != nullptr && p.kv_fp4 && a16(p.k_q4) && a16(p.v_q4) &&
                ((uintptr_t) p.k_q4 & 7) == 0) ? 6 : -1;
    if (p.k_q != nullptr)
        return (p.v_q != nullptr && p.k_scale != nullptr && p.v_scale != nullptr && a16(p.k_q) && a16(p.v_q) &&
                ((uintptr_t) p.k_scale & 7) == 0 && ((uintptr_t) p.v_scale & 7) == 0) ? 1 : -1;
    return (p.k_pool != nullptr && p.v_pool != nullptr && a16(p.k_pool) && a16(p.v_pool)) ? 0 : -1;
}
// the dynamic shared memory opt-in, once per device
template <int MODE> void opt_in(void (*kernel)(AttnArgs), size_t bytes) {
    static std::atomic<bool> done[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (!done[dev].load(std::memory_order_acquire)) {
        opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes), "qsa_dec_attn");
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);   // a hint
        done[dev].store(true, std::memory_order_release);
    }
}
template <int KIND> void opt_in_merge(void (*kernel)(AttnArgs), size_t bytes) {
    if (bytes <= 48 * 1024) return;
    static std::atomic<size_t> cap_set[64];
    const int dev = opt_in_device("qsa_dec_attn");
    if (bytes > cap_set[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (bytes > cap_set[dev].load(std::memory_order_relaxed)) {
            opt_in_check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes),
                         "qsa_dec_attn");
            cap_set[dev].store(bytes, std::memory_order_release);
        }
    }
}

// The launch shapes (a row's arithmetic is the same in each): a one-row call takes one row a block with six helper warps
// and all four tiles of a span staged at once; a wider call two rows a block (one sequence's whole-prefix rows share
// the tiles), one tile staged ahead.
constexpr int VNW_ONE = 8, VSTG_ONE = 4;
constexpr int VRP_WIDE = 2, VNW_WIDE = 2 * VRP_WIDE, VSTG_WIDE = 1;
template <bool SEG, bool FP4 = false> void verify_attn_launch(AttnArgs a, int n_rows, cudaStream_t st, void* merge_after) {
    a.n_chunks = v_spans(a.cap);
    a.n_rows = n_rows;
    const dim3 grid((unsigned) v_spans(a.cap), (unsigned) a.n_kv_heads, (unsigned) n_rows);
    const auto ordinary = [&] {
        constexpr auto k = verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE, SEG, FP4>;
        constexpr size_t bytes = sizeof(VSmemOf<VSTG_WIDE, FP4>);
        opt_in_merge<(FP4 ? 10 : 6) + SEG>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_WIDE), bytes, st, a);
    };
    if (n_rows == 1) {
        constexpr auto k = verify_attn<1, VNW_ONE, VSTG_ONE, SEG, FP4>;
        constexpr size_t bytes = sizeof(VSmemOf<VSTG_ONE, FP4>);
        opt_in_merge<(FP4 ? 8 : 4) + SEG>(k, bytes);
        launch_pdl(k, grid, dim3(32 * VNW_ONE), bytes, st, a);
    } else {
        if constexpr (SEG && G == 8) {
            if (a.tab.coop) {
                constexpr auto k = verify_attn<VRP_WIDE, VNW_WIDE, VSTG_WIDE, SEG, FP4, true>;
                constexpr size_t bytes = sizeof(VSmemOf<VSTG_WIDE, FP4>);
                opt_in_merge<14 + FP4>(k, bytes);
                launch_pdl(k, grid, dim3(32 * VNW_WIDE), bytes, st, a);
            } else ordinary();
        } else ordinary();
    }
    if (merge_after != nullptr) cudaStreamWaitEvent(st, (cudaEvent_t) merge_after, 0);
    const size_t mbytes = (size_t) 2 * a.n_chunks * sizeof(float);
    launch_pdl(verify_attn_merge, dim3((unsigned) (a.n_kv_heads * G), (unsigned) n_rows), dim3(THREADS), mbytes, st, a);
}

}  // namespace
}  // namespace Q4_NS
