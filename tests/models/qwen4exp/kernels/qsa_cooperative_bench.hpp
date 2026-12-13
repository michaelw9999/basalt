#pragma once

#include "qsa_cooperative_reference.hpp"

#include <functional>

namespace qsa_cooperative {
struct Traffic { uint64_t independent = 0, scheduled = 0, comparable = 0, shared = 0; };

inline std::vector<int32_t> dispatch_flags(const Fixture& f) {
    const int spans = (f.cap + k::kQsaCoopSpan - 1) / k::kQsaCoopSpan;
    std::vector<int32_t> flags(f.rows.size() * spans);
    const size_t payload = (size_t) spans * f.heads * (256 + 2);
    if (f.mode == 0 || f.rows.size() <= 1 || f.scratch_row < payload + spans ||
        std::none_of(f.coop.begin(), f.coop.end(), [](const auto& p) { return p.peer >= 0; })) return flags;
    for (size_t row = 0; row < f.rows.size(); ++row) {
        const float* at = f.candidate.scratch.get() + (row + 1) * f.scratch_row - spans;
        cuda(cudaMemcpy(flags.data() + row * spans, at, spans * sizeof(int32_t), cudaMemcpyDeviceToHost), "read dispatch decisions");
    }
    for (int32_t flag : flags) require(flag == 0 || flag == 1, "dispatch flag was not initialized");
    return flags;
}

inline void dispatched(const Fixture& f, bool expected) {
    const auto flags = dispatch_flags(f);
    const bool any = std::find(flags.begin(), flags.end(), 1) != flags.end();
    require(any == expected, expected ? "high-overlap fixture never ran cooperative attention" : "disjoint sparse tiles ran cooperative attention");
}

inline Traffic staging_traffic(const Fixture& f, bool observed = false) {
    Traffic result;
    const int spans = (f.cap + k::kQsaCoopSpan - 1) / k::kQsaCoopSpan;
    const auto flags = observed ? dispatch_flags(f) : std::vector<int32_t>{};
    const auto valid = [&](int row, int ordinal) {
        if (ordinal >= f.steps[row * k::kStepCount + k::kStepWidth]) return false;
        const int cell = f.ids[(size_t) row * f.cap + ordinal];
        return cell >= 0 && f.slots[f.rows[row].slot]->pages[cell / f.page_size] >= 0;
    };
    const auto span_identical = [&](int row, int peer, int span) {
        if (peer < 0 || peer >= row || (f.mode != 1 && f.mode != 6)) return false;
        const int e0 = span * k::kQsaCoopSpan;
        if (e0 + k::kQsaCoopSpan > f.cap) return false;
        const int w0 = f.steps[row * k::kStepCount + k::kStepWidth];
        const int nkv0 = f.steps[row * k::kStepCount + k::kStepNKv];
        const int w1 = f.steps[peer * k::kStepCount + k::kStepWidth];
        const int nkv1 = f.steps[peer * k::kStepCount + k::kStepNKv];
        const int lim = k::qsa_coop_span_limit(f.coop[row], f.mode == 6);
        if (w0 >= nkv0 || w1 >= nkv1 || e0 + k::kQsaCoopSpan > w0 || e0 + k::kQsaCoopSpan > w1 || lim <= 0) return false;
        for (int off = 0; off < k::kQsaCoopSpan; ++off) {
            const int ord = e0 + off;
            if (!valid(row, ord) || !valid(peer, ord)) return false;
            const int cell = f.ids[(size_t) row * f.cap + ord];
            const int other = f.ids[(size_t) peer * f.cap + ord];
            const int page = f.slots[f.rows[row].slot]->pages[cell / f.page_size];
            const int other_page = f.slots[f.rows[peer].slot]->pages[other / f.page_size];
            if (!k::qsa_coop_cell(cell, other, page, other_page, f.page_size, lim, f.page_mul)) return false;
        }
        return true;
    };
    for (int row = 0; row < (int) f.rows.size(); ++row) {
        const auto& descriptor = f.coop[row];
        const int peer = descriptor.peer;
        const int width = f.steps[row * k::kStepCount + k::kStepWidth];
        for (int ordinal = 0; ordinal < width; ++ordinal) {
            if (!valid(row, ordinal)) continue;
            const int sp = ordinal / k::kQsaCoopSpan;
            const bool exact_span = span_identical(row, peer, sp);
            const bool reused = exact_span && (!observed || flags[(size_t) row * spans + sp] == 1);
            const std::array<int, 4> bytes{f.code_row, f.code_row, f.mode == 1 ? 8 : 0, f.mode == 1 ? 8 : 0};
            for (int part = 0; part < 4; ++part) {
                if (!bytes[part]) continue;
                const uint64_t moved = (uint64_t) bytes[part] * f.kv_heads;
                result.independent += moved;
                if (peer >= 0 && peer < row && (f.mode == 1 || f.mode == 6)) result.comparable += moved;
                if (reused) result.shared += moved;
                else result.scheduled += moved;
            }
        }
    }
    return result;
}

inline double event_time(Fixture& f, int iterations, Device<uint8_t>* flush, const std::function<void()>& call) {
    cudaEvent_t start = nullptr, stop = nullptr;
    cuda(cudaEventCreate(&start), "create timing start");
    cuda(cudaEventCreate(&stop), "create timing stop");
    double elapsed = 0;
    for (int i = 0; i < iterations; ++i) {
        if (flush) cuda(cudaMemsetAsync(flush->get(), i & 255, flush->size(), f.stream), "flush L2 fixture");
        cuda(cudaEventRecord(start, f.stream), "record timing start");
        call();
        cuda(cudaEventRecord(stop, f.stream), "record timing stop");
        cuda(cudaEventSynchronize(stop), "wait timing stop");
        float ms = 0;
        cuda(cudaEventElapsedTime(&ms, start, stop), "read elapsed device time");
        elapsed += ms * 1000;
    }
    cuda(cudaEventDestroy(start), "destroy timing start");
    cuda(cudaEventDestroy(stop), "destroy timing stop");
    return elapsed / iterations;
}

inline void microbench(Fixture& f, int iterations) {
    const Traffic traffic = staging_traffic(f, true);
    std::printf("schedule prefix=%d mode=%d sessions=%zu rows=%zu independent_KV_bytes=%llu scheduled_KV_bytes=%llu same_tile_reuse=%.6f selected_component_overlap=%.6f\n",
                f.prefix, f.mode, f.segments.size(), f.rows.size(),
                (unsigned long long) traffic.independent, (unsigned long long) traffic.scheduled,
                (double) traffic.independent / std::max<uint64_t>(1, traffic.scheduled),
                (double) traffic.shared / std::max<uint64_t>(1, traffic.comparable));
    std::puts("byte counts follow GPU dispatch flags and describe requested KV staging, not measured DRAM/L2 traffic");
    std::puts("eviction-buffer mode touches a large allocation before timing; Nsight counters must qualify its cache state");
    cudaDeviceProp properties{};
    int device = 0;
    cuda(cudaGetDevice(&device), "get timing device");
    cuda(cudaGetDeviceProperties(&properties, device), "get timing device properties");
    Device<uint8_t> flush(std::max<size_t>((size_t) 128 << 20, (size_t) properties.l2CacheSize * 2));
    for (int cold : {0, 1})
        for (int operation = 0; operation < 3; ++operation) {
            const auto call = [&](bool shared) {
                Outputs& out = shared ? f.candidate : f.baseline;
                if (operation == 0) f.attention(shared, out);
                else if (operation == 1) f.indexer(shared, out);
                else f.both(shared, out);
            };
            for (int i = 0; i < 8; ++i) { call(false); call(true); }
            cuda(cudaStreamSynchronize(f.stream), "warm both kernel variants");
            double times[4];
            for (int run = 0; run < 4; ++run) {
                const bool candidate = run == 1 || run == 2;
                times[run] = event_time(f, iterations, cold ? &flush : nullptr, [&] { call(candidate); });
            }
            const double baseline = (times[0] + times[3]) / 2, candidate = (times[1] + times[2]) / 2;
            const char* name = operation == 0 ? "attention" : operation == 1 ? "indexer" : "attention+indexer";
            std::printf("ABBA %s %s iters=%d us=[%.6f,%.6f,%.6f,%.6f] ratio=%.6f",
                        cold ? "eviction-buffer" : "warm", name, iterations, times[0], times[1], times[2], times[3], baseline / candidate);
            if (operation == 0)
                std::printf(" requested_GB_s_A=%.6f scheduled_GB_s_B=%.6f",
                            traffic.independent / baseline / 1000, traffic.scheduled / candidate / 1000);
            std::putchar('\n');
        }
}
}  // namespace qsa_cooperative
