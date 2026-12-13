#include "qsa_cooperative_bench.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cerrno>
#include <climits>

namespace {
using namespace qsa_cooperative;

void isolated_rows(Fixture& f) {
    Device<k::QsaSeg> descriptor(1);
    for (int r = 0; r < (int) f.rows.size(); ++r) {
        descriptor.put({{f.rows[r].slot, 0, 1, 0}});
        const k::QsaSegTable table{f.d_slots.get(), descriptor.get(), descriptor.get(), 1, 1};
        const size_t offset = (size_t) r * f.heads * 256;
        k::qsa_dec_attn_seg(f.d_queries.get() + offset, table, f.mode, f.d_ids.get() + (size_t) r * f.cap,
                            f.d_steps.get() + r * k::kStepCount, f.cap, f.shape,
                            f.baseline.scratch.get() + (size_t) r * f.scratch_row,
                            f.baseline.attention.get() + offset, 1, f.stream,
                            f.d_gates.get() + offset * 2, f.baseline.gated.get() + offset,
                            f.baseline.q8.get() + offset / 32 * 36, f.mode == 6);
        cuda(cudaStreamSynchronize(f.stream), "finish isolated row");
    }
    exact_outputs(f, "every query run alone");
}

void descriptor_fallbacks(Fixture& f) {
    f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11);
    const auto original = f.coop;
    require(original[0].peer >= 0, "fallback test did not begin with shared physical pages");
    for (int failure = 0; failure < 6; ++failure) {
        f.coop = original;
        const int peer = f.coop[0].peer;
        if (failure == 0) f.coop[0].peer = (int) f.rows.size();
        if (failure == 1) f.coop[0].peer = 0;
        if (failure == 2) f.coop[peer].peer = -1;
        if (failure == 3) ++f.coop[peer].k_cells;
        if (failure == 4) f.coop[0].k_scale_cells = f.coop[peer].k_scale_cells = -1;
        if (failure == 5) f.coop[0].v_cells = f.coop[peer].v_cells = f.cells + 1;
        f.d_coop.put(f.coop);
        parity(f, "invalid physical pair falls back");
    }
    f.coop = original; f.d_coop.put(f.coop);
    Device<int32_t> control(k::kKvCtlInts);
    f.host_slots[0].map.ctl = control.get();
    f.d_slots.put(f.host_slots);
    parity(f, "streamed slot falls back");
    f.publish_slots();
    f.rows[1].slot = f.rows[0].slot;
    f.d_rows.put(f.rows);
    parity(f, "same-slot pair falls back");
    f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11);
    const int absent = (int) f.rows.size() - 1;
    const int peer = f.coop[absent].peer;
    f.rows[absent].slot = -1; f.coop[absent] = {};
    if (peer >= 0) f.coop[peer].peer = -1;
    f.d_rows.put(f.rows); f.d_coop.put(f.coop);
    parity(f, "inactive padded row");
}

void page_tables(Fixture& f) {
    const auto restore = [&] {
        for (auto& slot : f.slots)
            for (size_t p = 0; p < slot->pages.size(); ++p) slot->pages[p] = (int) p * f.page_mul;
        f.publish_slots();
    };
    f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11, 1);
    for (int variant = 0; variant < 4; ++variant) {
        restore();
        for (int slot = 0; slot < f.slot_count; ++slot) {
            auto& pages = f.slots[slot]->pages;
            if (variant == 0) for (size_t p = 7; p < pages.size(); p += 97) pages[p] = -1;
            if (variant == 1) std::swap(pages[0], pages[1]);
            if (variant == 2) std::swap(pages[0], pages[pages.size() - 1]);
            if (variant == 3 && slot % 2) std::swap(pages[1], pages[pages.size() - 2]);
        }
        f.publish_slots();
        parity(f, "masked or permuted physical row", variant == 2);
    }
    restore();
    f.window({1, 1, 1, 1, 1, 1}, 127);
    for (auto& slot : f.slots) std::fill(slot->pages.begin(), slot->pages.end(), -1);
    f.publish_slots();
    parity(f, "all selected cells masked", true);
    restore();
}

void mutate_cell(Fixture& f, int slot, int cell, uint32_t seed) {
    Slot& own = *f.slots[slot];
    for (int h = 0; h < f.kv_heads; ++h) {
        const uint64_t row = ((uint64_t) own.pages[cell / f.page_size] * f.kv_heads + h) * f.page_size + cell % f.page_size +
                             (uint64_t) f.tenant * f.page_size * f.kv_heads;
        own.key.overwrite(row * f.code_row, f.code_row, seed + h, &f.reservoir);
        own.value.overwrite(row * f.code_row, f.code_row, seed + 10 + h, &f.reservoir);
        if (f.mode == 1) {
            own.key_scale.overwrite(row * 8, 8, seed + 20 + h, &f.reservoir);
            own.value_scale.overwrite(row * 8, 8, seed + 30 + h, &f.reservoir);
        }
    }
}

void graph_lifecycle(Fixture& f) {
    f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11, 1);
    parity(f, "before graph capture");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cuda(cudaStreamBeginCapture(f.stream, cudaStreamCaptureModeThreadLocal), "begin cooperative capture");
    f.both(true, f.candidate);
    cuda(cudaStreamEndCapture(f.stream, &graph), "end cooperative capture");
    cuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate cooperative graph");
    const auto replay = [&](const char* label) {
        f.baseline.clear(f.stream); f.candidate.clear(f.stream);
        f.both(false, f.baseline);
        cuda(cudaGraphLaunch(executable, f.stream), "replay cooperative graph");
        cuda(cudaStreamSynchronize(f.stream), "finish cooperative graph");
        exact_outputs(f, label);
    };
    replay("initial captured group");
    auto previous = f.candidate.attention.read(f.rows.size() * f.heads * 256);
    for (int cell : {1, 2, 3, f.prefix / 2 + 3}) {
        mutate_cell(f, 0, cell, 900 + cell);
        f.certificates();
        replay("captured graph after unaligned COW");
        const auto now = f.candidate.attention.read(previous.size());
        const size_t row_values = (size_t) f.heads * 256;
        for (size_t r = 1; r < f.rows.size(); ++r)
            require(std::memcmp(now.data() + r * row_values, previous.data() + r * row_values,
                                row_values * sizeof(float)) == 0, "private rewrite contaminated another reader");
        previous = now;
    }
    for (Pool* pool : {&f.slots[0]->key, &f.slots[0]->value, &f.slots[0]->index})
        pool->reset(4001, &f.reservoir);
    if (f.mode == 1) {
        f.slots[0]->key_scale.reset(4002, &f.reservoir);
        f.slots[0]->value_scale.reset(4003, &f.reservoir);
    }
    f.certificates();
    replay("captured graph after donor position-zero reset");
    auto& target = *f.slots[1]; auto& donor = *f.slots[0];
    const uint64_t code_bytes = (uint64_t) f.prefix * f.kv_heads * f.code_row * f.page_mul;
    const uint64_t scale_bytes = (uint64_t) f.prefix * f.kv_heads * 8 * f.page_mul;
    target.key.remap(donor.key, code_bytes, 6001, &f.reservoir);
    target.value.remap(donor.value, code_bytes, 6002, &f.reservoir);
    if (f.mode == 1) {
        target.key_scale.remap(donor.key_scale, scale_bytes, 6003, &f.reservoir);
        target.value_scale.remap(donor.value_scale, scale_bytes, 6004, &f.reservoir);
    }
    target.index.remap(donor.index, (uint64_t) (f.prefix / 4) * f.stride * 4, 6005, &f.reservoir);
    f.certificates();
    replay("captured graph after replacement mapping");
    const auto saved = f.coop;
    std::fill(f.coop.begin(), f.coop.end(), k::QsaCoopRow{});
    f.d_coop.put(f.coop);
    replay("captured graph with no sharing certificates");
    f.coop = saved; f.d_coop.put(f.coop);
    replay("captured graph with sharing restored");
    cuda(cudaGraphExecDestroy(executable), "destroy cooperative graph executable");
    cuda(cudaGraphDestroy(graph), "destroy cooperative graph");
    const auto before_destruction = f.candidate.attention.read(f.rows.size() * f.heads * 256);
    f.rows.erase(f.rows.begin()); f.segments.erase(f.segments.begin()); f.planner_rows.erase(f.planner_rows.begin());
    for (auto& row : f.rows) --row.first;
    for (auto& segment : f.segments) --segment.first;
    f.steps.erase(f.steps.begin(), f.steps.begin() + k::kStepCount);
    f.ids.erase(f.ids.begin(), f.ids.begin() + f.cap);
    f.queries.erase(f.queries.begin(), f.queries.begin() + f.heads * 256);
    f.gates.erase(f.gates.begin(), f.gates.begin() + f.heads * 512);
    f.index_queries.erase(f.index_queries.begin(), f.index_queries.begin() + 4 * f.idx_dim);
    f.slots[0].reset();
    f.publish_slots(); f.certificates();
    f.d_rows.put(f.rows); f.d_segments.put(f.segments); f.d_steps.put(f.steps); f.d_ids.put(f.ids);
    f.d_queries.put(f.queries); f.d_gates.put(f.gates); f.d_index_queries.put(f.index_queries);
    parity(f, "shared readers after source destruction", true);
    const auto surviving = f.candidate.attention.read(f.rows.size() * f.heads * 256);
    require(std::memcmp(surviving.data(), before_destruction.data() + f.heads * 256,
                        surviving.size() * sizeof(float)) == 0, "destroying the source changed a surviving reader");
}

void refusal(Fixture& f) {
    f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11);
    auto& array = f.slots[1]->key.memory;
    const uint64_t shared = array.shared_prefix_with(f.slots[0]->key.memory, array.backed());
    require(shared > 0, "refusal test has no shared pages");
    size_t free = 0, total = 0;
    cuda(cudaMemGetInfo(&free, &total), "read reserve refusal bound");
    std::string error;
    require(!array.privatize_from(1, (uint64_t) total + 1, error), "reserve pressure did not refuse COW");
    require(array.usable() && array.shared_prefix_with(f.slots[0]->key.memory, array.backed()) == shared,
            "refused COW changed physical sharing");
    f.certificates();
    parity(f, "reserve refusal preserves shared readers");
    mutate_cell(f, 1, 1, 7001);
    f.certificates();
    parity(f, "COW recovers after reserve refusal");
}

void selected_by_indexer(Fixture& f) {
    f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11, 1);
    Device<int32_t> baseline(f.rows.size() * f.cap), candidate(f.rows.size() * f.cap);
    f.indexer(false, f.baseline); f.indexer(true, f.candidate);
    k::qsa_block_topk(f.baseline.scores.get(), f.d_steps.get(), f.rows.size(), f.blocks, f.cap, f.shape, baseline.get(), f.stream);
    k::qsa_block_topk(f.candidate.scores.get(), f.d_steps.get(), f.rows.size(), f.blocks, f.cap, f.shape, candidate.get(), f.stream);
    cuda(cudaStreamSynchronize(f.stream), "finish independent sparse selections");
    exact(baseline, candidate, f.rows.size() * f.cap, "sparse indexer top-K cells");
    f.ids = baseline.read(); f.d_ids.put(f.ids);
    parity(f, "indexer scores through independent top-K and attention", true);
}

void suite(int mode) {
    {
        Fixture f(mode, 16384, 32);
        for (int sessions : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32}) {
            f.window(std::vector<int>(sessions, 1), f.prefix + 11);
            parity(f, "identical selected prefix", sessions == 2);
            const bool expect_coop = sessions >= 2 && (mode == 6 || (mode == 1 && f.coop[0].k_scale_cells > 0));
            if (sessions >= 2) dispatched(f, expect_coop);
            if (expect_coop) {
                const auto fl = dispatch_flags(f);
                const int spans = (f.cap + k::kQsaCoopSpan - 1) / k::kQsaCoopSpan;
                require(fl[15] == 1 && fl[16] == 0, "partial tail span 16 must stay ordinary while full span 15 cooperates");
                require(fl[spans + 15] == 1 && fl[spans + 16] == 0, "peer partial tail flag mismatch");
            }
            f.window(std::vector<int>(sessions, 1), f.prefix + 11, 1, true);
            parity(f, "diverse private continuations", sessions == 6);
            if (sessions == 32) isolated_rows(f);
        }
        if (mode == 6) {
            // Single-entry difference inside an otherwise identical span must fall back cleanly on just that span.
            f.window({1, 1}, f.prefix + 11, 0);
            const int saved_id = f.ids[1 * f.cap + 127];
            f.ids[1 * f.cap + 127] = saved_id - 1;
            f.d_ids.put(f.ids);
            parity(f, "single-entry difference disables span 0 only", true);
            const auto fl1 = dispatch_flags(f);
            require(fl1[0] == 0 && fl1[1] == 1, "single-entry mismatch did not fall back on span 0 while preserving span 1");
            // Nonadjacent pair (0 and 3) with identical spans while inner rows (1 and 2) diverge.
            f.window({1, 1, 1, 1}, f.prefix + 11, 4);
            const int32_t lim = std::min(f.coop[0].k_cells, f.coop[0].v_cells);
            for (int r = 0; r < 4; ++r) {
                f.coop[r] = {};
                if (r == 0 || r == 3) {
                    f.coop[r].peer = (r == 0 ? 3 : 0);
                    f.coop[r].k_cells = f.coop[r].v_cells = lim;
                }
            }
            for (int off = 0; off < 256; ++off) f.ids[3 * f.cap + off] = f.ids[0 * f.cap + off];
            f.d_coop.put(f.coop); f.d_ids.put(f.ids);
            parity(f, "nonadjacent identical sparse pair", true);
            const auto fl_na = dispatch_flags(f);
            const int spans = (f.cap + k::kQsaCoopSpan - 1) / k::kQsaCoopSpan;
            require(fl_na[0] == 1 && fl_na[3 * spans] == 1 && fl_na[1 * spans] == 0, "nonadjacent pair flag mismatch");
            // Mixed dense-sparse pair: dense row (pos=2000 -> width==n_kv) paired with sparse row must fall back.
            f.window({1, 1}, 2000, 0);
            f.steps[1 * k::kStepCount + k::kStepNKv] = f.prefix + 11;
            f.d_steps.put(f.steps);
            parity(f, "mixed dense-sparse pair falls back", true);
            dispatched(f, false);
        }
        for (int start : {0, 1, 30, 31, 32, 126, 127, 128, 2047, 2050, 2051}) {
            f.window({1, 3, 2, 4, 1, 6}, start, 1);
            parity(f, "unequal windows across tile/span/sparse boundaries");
        }
        for (int selection : {2, 3}) {
            f.window({2, 4, 1, 3, 4, 2}, f.prefix + 11, selection);
            parity(f, "selection permutation or repeated ordinal");
        }
        f.window({1, 1, 1, 1, 1, 1}, f.prefix + 11, 4);
        require(staging_traffic(f).shared == 0, "disjoint sparse selection fixture has overlapping tiles");
        parity(f, "shared physical pages with disjoint sparse selections", true);
        dispatched(f, false);
        f.window(std::vector<int>(32, 8), f.prefix + 11, 1);
        parity(f, "maximum verification table");
        f.window({1, 1}, f.prefix + 11);
        for (size_t q = 0; q < f.queries.size(); ++q) f.queries[q] += ((int) (noise(q, 81) % 9) - 4) * 0.00001f;
        f.d_queries.put(f.queries);
        parity(f, "nonrepresentable query inputs", true);
        selected_by_indexer(f);
        descriptor_fallbacks(f);
        page_tables(f);
        refusal(f);
        graph_lifecycle(f);
    }
    {
        Fixture grouped(mode, 8192, 6, 1, false, 20, 19);
        grouped.window({2, 3, 4, 1, 6, 2}, grouped.prefix + 11, 1);
        parity(grouped, "grouped layer pages and strided indexer", true);
        if (mode == 1 || mode == 6) dispatched(grouped, true);
        graph_lifecycle(grouped);
    }
    {
        Fixture groups(mode, 16384, 6, 3, true);
        groups.window({2, 3, 1, 2, 3, 1}, groups.prefix + 11, 1);
        parity(groups, "independent physical sharing groups with reservoir");
        for (const auto& p : groups.coop)
            if (p.peer >= 0) require(groups.rows[p.peer].slot % 3 == groups.rows[&p - groups.coop.data()].slot % 3,
                                     "planner paired distinct physical groups");
    }
    {
        Fixture unrelated(mode, 16384, 6, 6);
        unrelated.window({1, 2, 3, 4, 2, 1}, unrelated.prefix + 11, 1);
        parity(unrelated, "no physically shared pages");
        for (const auto& p : unrelated.coop) require(p.peer < 0 && p.index_row < 0, "unrelated sessions acquired sharing metadata");
    }
    if (mode == 1) {
        Fixture scales(mode, 131072, 6);
        scales.window({1, 1, 1, 1, 1, 1}, scales.prefix + 11, 1);
        require(scales.coop[0].k_scale_cells > 0, "scale fixture did not share a physical granule");
        parity(scales, "shared codes and independent scale boundaries", true);
        dispatched(scales, true);
        scales.slots[1]->key_scale.overwrite(3 * 8, 8, 8231, &scales.reservoir);
        scales.certificates();
        require(scales.coop[1].k_scale_cells == 0, "private scale page retained sharing certificate");
        parity(scales, "shared codes with private scale rewrite", true);
        const auto fl6 = dispatch_flags(scales);
        const int spans = (scales.cap + k::kQsaCoopSpan - 1) / k::kQsaCoopSpan;
        for (int sp = 0; sp < spans; ++sp)
            require(fl6[1 * spans + sp] == 0, "row with privatized key scale kept cooperative attention");

        Fixture scales2(mode, 131072, 2);
        scales2.window({1, 1}, scales2.prefix + 11, 0);
        parity(scales2, "two-slot INT8 identical sparse with shared scales", true);
        dispatched(scales2, true);
        scales2.slots[1]->key_scale.overwrite(3 * 8, 8, 9137, &scales2.reservoir);
        scales2.certificates();
        require(scales2.coop[0].k_scale_cells == 0 && scales2.coop[1].k_scale_cells == 0,
                "two-slot private scale rewrite retained sharing certificate");
        parity(scales2, "two-slot INT8 private scale falls back completely", true);
        dispatched(scales2, false);
    }
}

int argument(const char* text, int low, int high) {
    errno = 0;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    require(errno == 0 && end && *end == '\0' && value >= low && value <= high, "invalid numeric test argument");
    return (int) value;
}
}  // namespace

int main(int argc, char** argv) {
    using namespace qsa_cooperative;
    require(argc <= 8, "usage: qsa_cooperative_parity [iters [prefix [sessions [mode [rows_per_session [selection [page_mul]]]]]]]");
    const int iterations = argc > 1 ? argument(argv[1], 0, 100000) : 0;
    const int prefix = argc > 2 ? argument(argv[2], 4096, INT_MAX / 64) : 16384;
    const int sessions = argc > 3 ? argument(argv[3], 1, 256) : 6;
    const int mode = argc > 4 ? argument(argv[4], 0, 6) : 1;
    const int rows = argc > 5 ? argument(argv[5], 1, 256) : 1;
    const int selection = argc > 6 ? argument(argv[6], 0, 4) : 1;
    const int multiplier = argc > 7 ? argument(argv[7], 1, 64) : 1;
    require(mode == 0 || mode == 1 || mode == 6, "mode must be FP16, INT8 or NVFP4");
    require(sessions * rows <= Fixture::max_rows, "requested window exceeds row capacity");
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0 || !c::vmm::supported()) {
        cudaGetLastError();
        std::puts("qsa_cooperative_parity: no CUDA device with virtual memory management; skipped");
        return 77;
    }
    namespace shape = basalt::models::qwen4exp;
    shape::active_shape_index_ref() = shape::kA3bShape;
    if (argc > 2 || iterations > 0) {
        Fixture fixture(mode, prefix, sessions, 1, false, multiplier);
        fixture.window(std::vector<int>(sessions, rows), prefix + 11, selection);
        parity(fixture, "requested geometry", true);
        if (iterations) microbench(fixture, iterations);
    } else {
        suite(1); suite(6);
        Fixture fp16(0, 16384, 6);
        fp16.window({2, 1, 3, 4, 2, 1}, fp16.prefix + 11, 1);
        parity(fp16, "FP16 attention fallback", true);
    }
    std::puts("qsa_cooperative_parity: all executed cases passed");
    return 0;
}
