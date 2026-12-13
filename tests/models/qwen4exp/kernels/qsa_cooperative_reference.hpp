#pragma once

#include "qsa_cooperative_fixture.hpp"

#include <limits>

namespace qsa_cooperative {
struct Errors {
    double absolute = 0, relative = 0, square = 0, norm = 0;
    size_t count = 0;
    void add(double got, double want) {
        require(std::isfinite(got) && std::isfinite(want), "nonfinite attention/reference result");
        const double error = std::abs(got - want);
        absolute = std::max(absolute, error);
        relative = std::max(relative, error / std::max(1e-12, std::abs(want)));
        square += error * error; norm += want * want; ++count;
    }
    double rms() const { return std::sqrt(square / std::max(norm, 1e-30)); }
};

inline double kv_value(const Fixture& f, const Slot& slot, int cell, int head, int dim, bool value) {
    const int page = slot.pages[cell / f.page_size];
    require(page >= 0, "CPU oracle tried to dequantize a masked page");
    const uint64_t row = ((uint64_t) page * f.kv_heads + head) * f.page_size + cell % f.page_size +
                         (uint64_t) f.tenant * f.page_size * f.kv_heads;
    const Pool& pool = value ? slot.value : slot.key;
    if (f.mode == 6) {
        k::block_q4_0 block{};
        const uint64_t at = row * 144 + (dim / 32) * 18;
        block.d = pool.scalar<uint16_t>(at);
        block.qs[dim % 16] = pool.byte(at + 2 + dim % 16);
        return nvfp4::value_of(block, dim % 32);
    }
    if (f.mode == 0) return __half2float(__ushort_as_half(pool.scalar<uint16_t>(row * 512 + dim * 2)));
    const Pool& scales = value ? slot.value_scale : slot.key_scale;
    const double scale = __half2float(__ushort_as_half(scales.scalar<uint16_t>(row * 8 + (dim / 64) * 2)));
    return pool.scalar<int8_t>(row * 256 + dim) * scale;
}

inline std::array<double, 256> cpu_attention(const Fixture& f, int row, int head, bool rounded = false) {
    const Slot& slot = *f.slots[f.rows[row].slot];
    const int width = f.steps[row * k::kStepCount + k::kStepWidth];
    const int kv_head = head / (f.heads / f.kv_heads);
    std::vector<double> scores(width, -std::numeric_limits<double>::infinity());
    std::vector<std::array<double, 256>> values(width);
    double maximum = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < width; ++i) {
        const int cell = f.ids[(size_t) row * f.cap + i];
        if (cell < 0 || slot.pages[cell / f.page_size] < 0) continue;
        double score = 0;
        for (int d = 0; d < 256; ++d) {
            double query = f.queries[((size_t) row * f.heads + head) * 256 + d];
            double key = kv_value(f, slot, cell, kv_head, d, false);
            double value = kv_value(f, slot, cell, kv_head, d, true);
            if (rounded && f.mode != 0) {
                query = __half2float(__float2half((float) query));
                key = __half2float(__float2half((float) key));
                value = __half2float(__float2half((float) value));
            }
            score += query * key;
            values[i][d] = value;
        }
        scores[i] = score / 16;
        maximum = std::max(maximum, scores[i]);
    }
    double denominator = 0;
    std::array<double, 256> result{};
    for (int i = 0; i < width; ++i) {
        if (!std::isfinite(scores[i])) continue;
        const double probability = std::exp(scores[i] - maximum);
        denominator += probability;
        for (int d = 0; d < 256; ++d) result[d] += probability * values[i][d];
    }
    if (denominator > 0) for (double& x : result) x /= denominator;
    if (f.mode == 6)
        for (int stride = 1; stride < 256; stride *= 2)
            for (int first = 0; first < 256; first += stride * 2)
                for (int d = 0; d < stride; ++d) {
                    const double a = result[first + d], b = result[first + d + stride];
                    result[first + d] = a + b; result[first + d + stride] = a - b;
                }
    if (f.mode == 6) for (double& x : result) x /= 16;
    return result;
}

inline void check_cpu(const Fixture& f, const char* label) {
    const size_t count = f.rows.size() * f.heads * 256;
    const auto attention = f.candidate.attention.read(count), gated = f.candidate.gated.read(count);
    const auto scores = f.candidate.scores.read(f.rows.size() * f.blocks);
    Errors raw_error, gate_error, index_error, rounded_error;
    const std::set<int> selected_rows{0, (int) f.rows.size() - 1};
    for (int row : selected_rows) {
        for (int head : {0, 7, 8, 15}) {
            const auto expected = cpu_attention(f, row, head);
            const auto rounded = cpu_attention(f, row, head, true);
            for (int d = 0; d < 256; ++d) {
                const size_t at = ((size_t) row * f.heads + head) * 256 + d;
                raw_error.add(attention[at], expected[d]);
                rounded_error.add(attention[at], rounded[d]);
                const double gate = f.gates[((size_t) row * f.heads + head) * 512 + 256 + d];
                gate_error.add(gated[at], expected[d] / (1 + std::exp(-gate)));
            }
        }
        const Slot& slot = *f.slots[f.rows[row].slot];
        const int n_bid = f.steps[row * k::kStepCount + k::kStepNBid];
        const int n_kv = f.steps[row * k::kStepCount + k::kStepNKv];
        const int increment = std::max(1, n_bid / 2048);
        std::set<int> selected_blocks{n_bid};
        for (int b = 0; b <= n_bid; b += increment) selected_blocks.insert(b);
        for (int b : selected_blocks) {
            double score = 0;
            for (int h = 0; h < 4; ++h) {
                double dot = 0;
                for (int d = 0; d < f.idx_dim; ++d) {
                    const double key = b == n_bid ? slot.dead_values[d]
                        : slot.index.scalar<float>(((uint64_t) b * f.stride + f.tenant * f.idx_dim + d) * 4);
                    dot += key * f.index_queries[((size_t) row * 4 + h) * f.idx_dim + d];
                }
                score += std::max(0.0, dot);
            }
            if (b == n_bid && n_kv % 4) score += 1e9;
            const double got = scores[(size_t) row * f.blocks + b];
            index_error.add(got, score);
            require(std::abs(got - score) / std::max(1.0, std::abs(score)) < 1e-5,
                    std::string(label) + ": indexer differs from CPU double");
        }
    }
    require(raw_error.rms() < 2e-3 && gate_error.rms() < 2e-3 && rounded_error.rms() < 2e-3,
            std::string(label) + ": attention differs from CPU double");
    std::printf("  CPU double %s: attention max_abs=%.9g max_rel=%.9g rel_rms=%.9g; gate max_abs=%.9g max_rel=%.9g rel_rms=%.9g; index max_abs=%.9g max_rel=%.9g\n",
                label, raw_error.absolute, raw_error.relative, raw_error.rms(), gate_error.absolute, gate_error.relative,
                gate_error.rms(), index_error.absolute, index_error.relative);
    std::printf("  CPU half-input/double %s: attention max_abs=%.9g max_rel=%.9g rel_rms=%.9g\n",
                label, rounded_error.absolute, rounded_error.relative, rounded_error.rms());
}

template <class T> inline void exact(const Device<T>& a, const Device<T>& b, size_t count, const char* label) {
    const auto x = a.read(count), y = b.read(count);
    for (size_t i = 0; i < count; ++i)
        if (std::memcmp(&x[i], &y[i], sizeof(T)) != 0) {
            std::fprintf(stderr, "%s differs at element %zu of %zu\n", label, i, count);
            std::exit(1);
        }
}
inline void exact_outputs(const Fixture& f, const char* label) {
    const size_t rows = f.rows.size(), count = rows * f.heads * 256;
    const auto scratch_a = f.baseline.scratch.read(rows * f.scratch_row);
    const auto scratch_b = f.candidate.scratch.read(rows * f.scratch_row);
    const size_t partials = f.mode == 0 ? f.scratch_row : (size_t) ((f.cap + 127) / 128) * f.heads * (256 + 2);
    for (size_t row = 0; row < rows; ++row)
        require(std::memcmp(scratch_a.data() + row * f.scratch_row, scratch_b.data() + row * f.scratch_row,
                            partials * sizeof(float)) == 0, "attention partial accumulators/maxima/denominators differ");
    exact(f.baseline.attention, f.candidate.attention, count, "attention");
    exact(f.baseline.gated, f.candidate.gated, count, "gated attention");
    exact(f.baseline.q8, f.candidate.q8, count / 32 * 36, "Q8 output");
    exact(f.baseline.scores, f.candidate.scores, rows * f.blocks, "indexer scores");
    f.baseline.guard(); f.candidate.guard();
    std::printf("  %s mode=%d sessions=%zu rows=%zu: baseline max_abs=0 max_rel=0, scratch/attention/gate/Q8/index bitwise\n",
                label, f.mode, f.segments.size(), rows);
}
inline void parity(Fixture& f, const char* label, bool cpu = false) {
    f.baseline.clear(f.stream); f.candidate.clear(f.stream);
    f.both(false, f.baseline); f.both(true, f.candidate);
    cuda(cudaStreamSynchronize(f.stream), "finish attention/indexer parity");
    exact_outputs(f, label);
    if (cpu) check_cpu(f, label);
}
}  // namespace qsa_cooperative
