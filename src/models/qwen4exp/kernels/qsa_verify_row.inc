// The row arithmetic is shared by ordinary and cooperative staging.
struct VerifyRow {
    uint32_t qf[HD / 16][2];
    float acc[HD / 16][4];
    float m_run[2], l_run[2];

    __device__ __forceinline__ void init(const AttnArgs& a, int row, int kvh, int lane) {
        const int gid = lane >> 2, lid = lane & 3;
        const float* q = a.q + ((size_t) row * (a.n_kv_heads * G) + kvh * G + gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = __ldg(reinterpret_cast<const float2*>(q + 16 * k));
            const float2 x1 = __ldg(reinterpret_cast<const float2*>(q + 16 * k + 8));
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
        m_run[0] = m_run[1] = -INFINITY;
        l_run[0] = l_run[1] = 0.0f;
    }

    template <class Map>
    __device__ __forceinline__ void key(const __half* tile, Map map, int w, int lane, bool v0, bool v1,
                                        uint32_t (&pb)[2], float (&al)[2]) {
        constexpr float SL2 = 1.4426950408889634f / 16.0f;
        const float NEG = -INFINITY;
        const int gid = lane >> 2, lid = lane & 3;
        // four independent accumulators over the dimensions (k mod 4), added pairwise
        float sq[4][4] = {};
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            uint32_t af[4];
            ldsm_x4(af, tile + map(w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * VROW + k * 16 + (lane >> 4) * 8);
            mma_16816(sq[k & 3], af, qf[k][0], qf[k][1]);
        }
        float sc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);
        // sc: entries (w*16 + gid, w*16 + gid + 8) x heads (2 lid, 2 lid + 1)
        const float x0 = v0 ? sc[0] * SL2 : NEG, x1 = v0 ? sc[1] * SL2 : NEG;
        const float x2 = v1 ? sc[2] * SL2 : NEG, x3 = v1 ? sc[3] * SL2 : NEG;
        float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o));
        }
        const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
        // a head with no valid entry yet keeps -inf: zero probabilities, scale one
        const float b0 = mn0 == NEG ? 0.0f : mn0, b1 = mn1 == NEG ? 0.0f : mn1;
        al[0] = mn0 == NEG ? 1.0f : v_ex2(m_run[0] - mn0);
        al[1] = mn1 == NEG ? 1.0f : v_ex2(m_run[1] - mn1);
        m_run[0] = mn0;
        m_run[1] = mn1;
        const float p0 = v_ex2(x0 - b0), p1 = v_ex2(x1 - b1), p2 = v_ex2(x2 - b0), p3 = v_ex2(x3 - b1);
        l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
        l_run[1] = fmaf(l_run[1], al[1], p1 + p3);
        // the probabilities as the B operand (entries x heads), NInfer's compact_probabilities exchange
        const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
        const int src = lid * 8 + gid / 2;
        const unsigned sel = (gid & 1) ? 0x7632 : 0x5410;
        pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
        pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
    }

    template <class Map>
    __device__ __forceinline__ void value(const __half* tile, Map map, int w, int lane,
                                          const uint32_t (&pb)[2], const float (&al)[2]) {
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            acc[n][0] *= al[0];
            acc[n][1] *= al[1];
            acc[n][2] *= al[0];
            acc[n][3] *= al[1];
            uint32_t af[4];
            ldsm_x4_t(af, tile + map(w * 16 + (lane & 7) + (lane >> 4) * 8) * VROW + n * 16 + ((lane >> 3) & 1) * 8);
            mma_16816(acc[n], af, pb[0], pb[1]);
        }
    }

    template <int RP>
    __device__ __forceinline__ void finish(const AttnArgs& a, int row, int kvh, int span, int g, int w,
                                           int lane, bool live, VCombine<RP>& cb) {
        const int gid = lane >> 2, lid = lane & 3;
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o);
        }
        // warp 1's partial into warp 0's: weights from the larger maximum, acc0 * w0 + acc1 * w1
        __syncthreads();   // every tile read
        if (live && w == 1) {
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                cb.acc[g][2 * lid][16 * n + gid] = acc[n][0];
                cb.acc[g][2 * lid + 1][16 * n + gid] = acc[n][1];
                cb.acc[g][2 * lid][16 * n + gid + 8] = acc[n][2];
                cb.acc[g][2 * lid + 1][16 * n + gid + 8] = acc[n][3];
            }
            if (gid == 0) {
                cb.m[g][2 * lid] = m_run[0]; cb.m[g][2 * lid + 1] = m_run[1];
                cb.l[g][2 * lid] = l_run[0]; cb.l[g][2 * lid + 1] = l_run[1];
            }
        }
        __syncthreads();
        if (!live || w != 0) return;
        float w0[2], w1[2], mc[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float m1 = cb.m[g][2 * lid + j], l1 = cb.l[g][2 * lid + j];
            mc[j] = fmaxf(m_run[j], m1);
            w0[j] = l_run[j] > 0.0f ? v_ex2(m_run[j] - mc[j]) : 0.0f;
            w1[j] = l1 > 0.0f ? v_ex2(m1 - mc[j]) : 0.0f;
            l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
        }
        float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
        float* part_m = part_acc + (size_t) a.n_chunks * a.n_kv_heads * G * HD;
        float* part_l = part_m + (size_t) a.n_chunks * a.n_kv_heads * G;
        const int slot = kvh * a.n_chunks + span;
        float* pa = part_acc + (size_t) slot * G * HD;
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) {
            pa[(2 * lid) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid][16 * n + gid], w1[0], acc[n][0] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid] = fmaf(cb.acc[g][2 * lid + 1][16 * n + gid], w1[1], acc[n][1] * w0[1]);
            pa[(2 * lid) * HD + 16 * n + gid + 8] = fmaf(cb.acc[g][2 * lid][16 * n + gid + 8], w1[0], acc[n][2] * w0[0]);
            pa[(2 * lid + 1) * HD + 16 * n + gid + 8] =
                fmaf(cb.acc[g][2 * lid + 1][16 * n + gid + 8], w1[1], acc[n][3] * w0[1]);
        }
        if (gid == 0) {
            part_m[slot * G + 2 * lid] = mc[0];
            part_m[slot * G + 2 * lid + 1] = mc[1];
            part_l[slot * G + 2 * lid] = l_run[0];
            part_l[slot * G + 2 * lid + 1] = l_run[1];
        }
    }
};
