#include "models/qwen4exp/decode/verify/cooperative_plan.hpp"
#include "models/qwen4exp/decode/verify/batch_graph_plan.hpp"
#include "kernels/qsa_cooperative_selection.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {
namespace vd = basalt::core::verify_detail;
namespace k = basalt::kernels;
int checks = 0;
bool check(bool ok, const char* what) {
    ++checks;
    if (!ok) std::printf("cooperative plan: %s\n", what);
    return ok;
}

using Bounds = vd::SharedPrefixBounds;
using Row = vd::CooperativeRow;
using Plan = std::vector<k::QsaCoopRow>;

unsigned plan(const std::vector<Row>& rows, int slots, const std::vector<Bounds>& bounds,
              Plan& out, bool attention = true, bool indexer = true) {
    out.resize(rows.size());
    return vd::plan_cooperative_rows(rows.data(), (int) rows.size(), slots, bounds.data(),
                                    4, attention, indexer, out.data());
}

bool invariant(const std::vector<Row>& rows, int slots, const std::vector<Bounds>& bounds,
               const Plan& out) {
    for (int r = 0; r < (int) rows.size(); ++r) {
        const auto& p = out[r];
        if (p.peer >= 0) {
            if (!check(p.peer < (int) rows.size() && p.peer != r, "invalid peer")) return false;
            const auto& a = rows[r];
            const auto& b = rows[p.peer];
            const auto& certificate = bounds[(size_t) a.slot * slots + b.slot];
            const int64_t prefix = std::min(a.prefix, b.prefix);
            if (!check(k::qsa_coop_pair(p, out[p.peer], r, p.peer, (int) rows.size()), "asymmetric pair") ||
                !check(a.slot != b.slot && a.step == b.step, "incompatible rows paired") ||
                !check(std::min(p.k_cells, p.v_cells) >= k::kQsaCoopTile, "pair below tile threshold"))
                return false;
            const std::array<int, 4> actual{p.k_cells, p.v_cells, p.k_scale_cells, p.v_scale_cells};
            const std::array<int, 4> known{certificate.k_cells, certificate.v_cells,
                                          certificate.k_scale_cells, certificate.v_scale_cells};
            for (size_t c = 0; c < actual.size(); ++c)
                if (!check(actual[c] >= 0 && actual[c] <= std::max(0, known[c]) && actual[c] <= prefix,
                           "pair reads outside a component certificate or into a window write")) return false;
        }
        if (p.index_row >= 0) {
            if (!check(p.index_row <= r && out[p.index_row].index_row == p.index_row,
                       "indexer representative is not a canonical root")) return false;
            const auto& a = rows[p.index_row];
            const auto& b = rows[r];
            if (!check(p.index_blocks > 0, "empty indexer certificate")) return false;
            if (p.index_row != r) {
                const int64_t prefix = std::min(a.prefix, b.prefix) / 4;
                const int limit = a.slot == b.slot ? INT32_MAX
                    : bounds[(size_t) a.slot * slots + b.slot].index_blocks;
                if (!check(p.index_blocks <= limit && p.index_blocks <= prefix,
                           "indexer reads another session's private key or current spare row")) return false;
            }
        }
    }
    return true;
}

bool predicates() {
    k::QsaCoopRow a, b;
    a.peer = 1; b.peer = 0; a.k_cells = b.k_cells = 64;
    if (!check(k::qsa_coop_pair(a, b, 0, 1, 2), "K-only physical certificate rejected")) return false;
    a.k_cells = b.k_cells = 0; a.v_cells = b.v_cells = 33;
    if (!check(k::qsa_coop_pair(a, b, 0, 1, 2), "V-only physical certificate rejected")) return false;
    for (int field = 0; field < 4; ++field) {
        a.k_cells = b.k_cells = 64; a.v_cells = b.v_cells = 65;
        a.k_scale_cells = b.k_scale_cells = 0; a.v_scale_cells = b.v_scale_cells = 13;
        int32_t* fields[] = {&b.k_cells, &b.v_cells, &b.k_scale_cells, &b.v_scale_cells};
        ++*fields[field];
        if (!check(!k::qsa_coop_pair(a, b, 0, 1, 2), "unequal component bounds accepted")) return false;
    }
    b = a; b.peer = 0;
    for (const auto& indices : {std::array<int, 3>{-1, 1, 2}, {0, -1, 2}, {0, 0, 2}, {0, 2, 2}, {0, 1, 1}})
        if (!check(!k::qsa_coop_pair(a, b, indices[0], indices[1], indices[2]), "invalid peer indices accepted"))
            return false;
    a.k_scale_cells = b.k_scale_cells = -1;
    if (!check(!k::qsa_coop_pair(a, b, 0, 1, 2), "negative scale bound accepted")) return false;

    // Membership in a finite set of shared logical and physical cells is the independent oracle.
    for (int size = 1; size <= 5; ++size)
        for (int limit = 0; limit <= 11; ++limit) {
            std::set<int> shared;
            for (int i = 0; i < limit; ++i) shared.insert(i);
            for (int cell = -1; cell <= 12; ++cell)
                for (int other = -1; other <= 12; ++other)
                    for (int page = -1; page <= 5; ++page)
                        for (int peer_page = -1; peer_page <= 5; ++peer_page) {
                            const bool expected = shared.count(cell) && cell == other && page >= 0 &&
                                page == peer_page && page == cell / size;
                            if (!check(k::qsa_coop_cell(cell, other, page, peer_page, size, limit) == expected,
                                       "logical/physical cell identity mismatch")) return false;
                        }
        }
    for (int multiplier : {1, 2, 20, 40})
        for (int cell = 0; cell < 257; ++cell) {
            const int page = (cell / 4) * multiplier;
            if (!check(k::qsa_coop_cell(cell, cell, page, page, 4, 257, multiplier), "grouped resident page rejected") ||
                !check(!k::qsa_coop_cell(cell, cell, page + 1, page + 1, 4, 257, multiplier),
                       "remapped grouped page accepted")) return false;
        }
    return check(!k::qsa_coop_cell(1, 1, INT32_MAX, INT32_MAX, INT32_MAX, INT32_MAX),
                 "physical address multiplication overflowed") &&
           check(k::qsa_coop_cell(INT32_MAX - 1, INT32_MAX - 1, 0, 0, INT32_MAX, INT32_MAX),
                 "largest valid cell rejected") &&
           check(!k::qsa_coop_cell(0, 0, 0, 0, 0, 1), "zero page size accepted") &&
           check(!k::qsa_coop_cell(0, 0, 0, 0, -1, 1), "negative page size accepted");
}

bool work_floor() {
    if (!check(!k::qsa_coop_use(UINT32_MAX, UINT32_MAX, 0, 256, 2), "empty span enabled cooperation") ||
        !check(!k::qsa_coop_use(UINT32_MAX, UINT32_MAX, 257, 256, 2), "oversized span enabled cooperation") ||
        !check(!k::qsa_coop_use(UINT32_MAX, UINT32_MAX, 128, 0, 2), "zero row width enabled cooperation") ||
        !check(!k::qsa_coop_use(UINT32_MAX, UINT32_MAX, 128, 256, 0), "zero head count enabled cooperation") ||
        !check(!k::qsa_coop_use(0, UINT32_MAX, 128, 256, 2), "scale-only savings crossed the code work floor") ||
        !check(!k::qsa_coop_use(UINT32_MAX, UINT32_MAX, 128, UINT32_MAX, UINT32_MAX),
               "minimum payload multiplication overflowed")) return false;
    std::mt19937 rng(0xc00a11);
    for (int trial = 0; trial < 50000; ++trial) {
        const uint32_t codes = rng() % 65537, scales = rng() % 4097;
        const uint32_t entries = 1 + rng() % 256, heads = 1 + rng() % 16;
        const uint32_t row = trial & 1 ? 256 : 144;
        const uint64_t saved = ((uint64_t) codes + scales) * heads;
        const uint64_t metadata = (uint64_t) entries * (heads + 1) * 64 + (4 * heads + 2) * sizeof(int32_t);
        const bool expected = codes >= (uint64_t) 32 * row && saved > metadata;
        if (!check(k::qsa_coop_use(codes, scales, entries, row, heads) == expected,
                   "analytical payload/metadata crossover mismatch")) return false;
    }
    return true;
}

bool graph_selection() {
    for (uint32_t mask : {uint32_t{0}, uint32_t{1}, uint32_t{0x80000000}, UINT32_MAX})
        for (int held = 0; held < 16; ++held) {
            const bool shared = held & 1, ordinary = held & 2, side = held & 4, gdn = held & 8;
            const auto choice = vd::choose_held_batch_graph(mask, shared, ordinary, side, gdn);
            if (!check(choice.ready == ((shared || ordinary) && side && gdn), "graph readiness ignored a missing window or commit") ||
                !check(choice.sharing == (choice.ready && shared ? mask : 0), "graph selection retained an unavailable sharing mask"))
                return false;
        }
    const auto saved = vd::choose_held_batch_graph(0x10001, true, true, true, true);
    const auto remapped = vd::choose_held_batch_graph(0x20002, false, true, true, true);
    const auto evicted = vd::choose_held_batch_graph(0x20002, false, false, true, true);
    return check(saved.ready && saved.sharing == 0x10001, "held shared graph not selected") &&
           check(remapped.ready && remapped.sharing == 0, "changed physical group did not choose the ordinary graph") &&
           check(!evicted.ready, "stale commits manufactured an available window graph");
}

bool selection_fixture() {
    std::mt19937 random(92313);
    for (int pos : {0, 1, 30, 31, 32, 126, 127, 128, 2047, 2048, 2049, 2050, 2051, 4096, 16395, 97182, 1048587})
        for (int kind = 0; kind <= 4; ++kind)
            for (int slot = 0; slot < 6; ++slot) {
                const int width = std::min(pos + 1, 2051);
                const auto cells = qsa_cooperative::selection_cells(pos, width, kind, slot, random);
                if (!check((int) cells.size() == width, "GPU fixture selected the wrong number of cells")) return false;
                for (int cell : cells)
                    if (!check(cell >= 0 && cell <= pos, "GPU fixture selected an unallocated cell")) return false;
                const std::set<int> unique(cells.begin(), cells.end());
                const size_t expected = kind == 3 && width > 3 ? width - 1 : width;
                if (!check(unique.size() == expected, "GPU fixture introduced an unintended duplicate") ||
                    !check(kind == 2 || std::is_sorted(cells.begin(), cells.end()), "GPU fixture selection is not ordered")) return false;
            }
    for (int prefix : {4096, 16384, 97171, 1048576}) {
        const auto a = qsa_cooperative::selection_cells(prefix + 25, 2051, 4, 2, random);
        const auto b = qsa_cooperative::selection_cells(prefix + 32, 2051, 4, 3, random);
        std::set<int> shared(a.begin(), a.end());
        for (int cell : b)
            if (!check(cell >= prefix || !shared.count(cell), "disjoint GPU fixture shares prefix cells")) return false;
    }
    return true;
}

bool boundaries() {
    std::vector<Row> rows{{0, 0, 1000}, {1, 0, 1000}};
    std::vector<Bounds> bounds(4);
    Plan out;
    for (int n : {0, 1, 31, 32, 33, 255, 1001, INT32_MAX}) {
        bounds[1] = bounds[2] = {n, n, n, n, n};
        const unsigned kinds = plan(rows, 2, bounds, out);
        if (!check(bool(kinds & vd::CooperateAttention) == (n >= 32), "attention tile crossover") ||
            !check(bool(kinds & vd::CooperateIndexer) == (n > 0), "indexer first shared key crossover") ||
            !invariant(rows, 2, bounds, out)) return false;
    }
    bounds[1] = bounds[2] = {999, 700, 600, 300, 220};
    for (int64_t prefix : std::array<int64_t, 9>{0, 1, 3, 4, 31, 32, 33, 999, int64_t(INT32_MAX) + 100}) {
        rows[1].prefix = prefix;
        plan(rows, 2, bounds, out);
        if (!invariant(rows, 2, bounds, out)) return false;
    }
    rows[1].prefix = 1000;
    bounds[1] = {100, 80, 75, 50, 20};
    bounds[2] = {80, 100, 25, 70, 12};
    plan(rows, 2, bounds, out);
    if (!check(out[0].k_cells == 80 && out[0].v_cells == 80 && out[0].k_scale_cells == 25 &&
               out[0].v_scale_cells == 50 && out[1].index_blocks == 12,
               "asymmetric certificates did not use their intersection") ||
        !invariant(rows, 2, bounds, out)) return false;
    bounds[2] = {};
    if (!check(plan(rows, 2, bounds, out) == 0, "one-sided stale identity was accepted")) return false;
    bounds[1] = bounds[2] = {999, 700, 600, 300, 220};
    rows[1].step = 1;
    if (!check(!(plan(rows, 2, bounds, out) & vd::CooperateAttention), "different speculative ordinals paired"))
        return false;
    rows[1].slot = 0;
    if (!check(plan(rows, 2, bounds, out) == 0, "single-session rows enabled cooperative path")) return false;
    rows[1] = {1, 0, 1000};
    if (!check(plan(rows, 2, bounds, out, false, false) == 0, "disabled planner emitted work")) return false;
    for (const auto& p : out)
        if (!check(p.peer == -1 && p.index_row == -1, "disabled planner retained stale descriptors")) return false;
    bounds[1] = bounds[2] = {-1, -300, -5, -2, -1};
    if (!check(plan(rows, 2, bounds, out) == 0, "negative certificates enabled work")) return false;
    bounds[1] = bounds[2] = {100, 100, 0, 0, 25};
    for (const Row bad : {Row{-1, 0, 1000}, Row{2, 0, 1000}, Row{1, -1, 1000}, Row{1, 0, -1}}) {
        rows[1] = {1, 0, 1000};
        plan(rows, 2, bounds, out);
        rows[1] = bad;
        if (!check(plan(rows, 2, bounds, out) == 0, "invalid row emitted work")) return false;
        for (const auto& p : out)
            if (!check(p.peer == -1 && p.index_row == -1, "invalidation left graph replay metadata")) return false;
    }
    k::QsaCoopRow stale;
    stale.peer = 3;
    if (!check(vd::plan_cooperative_rows(nullptr, 1, 2, bounds.data(), 4, true, true, &stale) == 0 &&
               stale.peer == -1, "null input did not clear stale metadata")) return false;
    return check(vd::plan_cooperative_rows(nullptr, 0, 0, nullptr, 0, true, true, nullptr) == 0,
                 "empty batch rejected");
}

bool groups() {
    std::vector<Row> rows{{0, 0, 1000}, {1, 0, 1000}, {2, 0, 1000}, {3, 0, 1000}, {0, 1, 1000}, {2, 1, 1000}};
    std::vector<Bounds> bounds(16);
    const auto edge = [&](int a, int b, int n) {
        bounds[(size_t) a * 4 + b] = bounds[(size_t) b * 4 + a] = {n, n, n / 2, n / 4, n / 4};
    };
    edge(0, 1, 100); edge(0, 2, 200); edge(0, 3, 200); edge(1, 3, 90);
    Plan out, again;
    plan(rows, 4, bounds, out);
    if (!check(out[0].peer == 2 && out[1].peer == 3 && out[4].peer == 5,
               "longest physical prefix or stable tie selection") || !invariant(rows, 4, bounds, out)) return false;
    plan(rows, 4, bounds, again);
    if (!check(std::memcmp(out.data(), again.data(), out.size() * sizeof(out[0])) == 0,
               "unchanged grouping was not deterministic")) return false;
    std::fill(bounds.begin(), bounds.end(), Bounds{});
    plan(rows, 4, bounds, out);
    for (const auto& p : out)
        if (!check(p.peer == -1 && p.index_row == -1, "reset retained an old physical group")) return false;

    std::mt19937 rng(0x91eac7);
    for (int n : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 128, 256}) {
        const int slots = std::min(n, 48);
        for (int pass = 0; pass < 12; ++pass) {
            rows.clear(); bounds.assign((size_t) slots * slots, {});
            for (int a = 0; a < slots; ++a)
                for (int b = a + 1; b < slots; ++b) {
                    if (a % 3 != b % 3) continue;
                    const int count = 32 + (int) (rng() % 4096);
                    const Bounds p{count, count - 1, (int) (rng() % 2048), (int) (rng() % 2048), count / 4};
                    bounds[(size_t) a * slots + b] = bounds[(size_t) b * slots + a] = p;
                }
            for (int r = 0; r < n; ++r) rows.push_back({r % slots, r / slots, (int64_t) (rng() % 6144)});
            if (pass & 1) std::reverse(rows.begin(), rows.end());
            if (pass & 2) std::shuffle(rows.begin(), rows.end(), rng);
            plan(rows, slots, bounds, out);
            if (!invariant(rows, slots, bounds, out)) return false;
            plan(rows, slots, bounds, again);
            if (!check(std::memcmp(out.data(), again.data(), out.size() * sizeof(out[0])) == 0,
                       "random grouping was not deterministic")) return false;
        }
    }
    return true;
}

struct Online {
    double maximum = -std::numeric_limits<double>::infinity(), denominator = 0;
    std::array<double, 3> values{};
};
Online combine(const Online& a, const Online& b) {
    if (a.denominator == 0) return b;
    if (b.denominator == 0) return a;
    Online c;
    c.maximum = std::max(a.maximum, b.maximum);
    const double x = std::exp(a.maximum - c.maximum), y = std::exp(b.maximum - c.maximum);
    c.denominator = x * a.denominator + y * b.denominator;
    for (size_t d = 0; d < c.values.size(); ++d) c.values[d] = x * a.values[d] + y * b.values[d];
    return c;
}

bool union_and_softmax() {
    std::mt19937 rng(0x7e115);
    for (int pass = 0; pass < 120; ++pass) {
        const int count = 1 + pass % 32;
        std::vector<std::array<int, 32>> selected(count);
        std::map<int, uint32_t> union_mask;
        for (int r = 0; r < count; ++r)
            for (int i = 0; i < 32; ++i) {
                const int cell = rng() % 9 == 0 ? -1 : (int) (rng() % 64);
                selected[r][i] = cell;
                if (cell >= 0) union_mask[cell] |= uint32_t(1) << r;
            }
        for (int r = 0; r < count; ++r) {
            Online all, prefix, tail;
            double direct_denominator = 0;
            std::array<double, 3> direct_values{};
            double maximum = -std::numeric_limits<double>::infinity();
            for (int cell : selected[r]) if (cell >= 0) maximum = std::max(maximum, (cell - 31.0) * (pass + 1));
            for (int cell : selected[r]) {
                if (cell < 0) continue;
                if (!check(union_mask[cell] & (uint32_t(1) << r), "union lost a participating session")) return false;
                Online one;
                one.maximum = (cell - 31.0) * (pass + 1);
                one.denominator = 1;
                for (size_t d = 0; d < one.values.size(); ++d) one.values[d] = std::sin(cell + 0.25 * r + d);
                all = combine(all, one);
                (cell < 32 ? prefix : tail) = combine(cell < 32 ? prefix : tail, one);
                const double weight = std::exp(one.maximum - maximum);
                direct_denominator += weight;
                for (size_t d = 0; d < direct_values.size(); ++d) direct_values[d] += weight * one.values[d];
            }
            for (const auto& entry : union_mask) {
                const bool originally_selected = std::find(selected[r].begin(), selected[r].end(), entry.first) != selected[r].end();
                if (!check(bool(entry.second & (uint32_t(1) << r)) == originally_selected,
                           "union gave a session another session's selected cell")) return false;
            }
            const Online merged = combine(prefix, tail);
            if (direct_denominator == 0) {
                if (!check(all.denominator == 0 && merged.denominator == 0, "all-masked softmax became nonempty")) return false;
                continue;
            }
            for (size_t d = 0; d < direct_values.size(); ++d) {
                const double expected = direct_values[d] / direct_denominator;
                if (!check(std::abs(all.values[d] / all.denominator - expected) < 2e-14 &&
                           std::abs(merged.values[d] / merged.denominator - expected) < 2e-14,
                           "independent online softmax combination law")) return false;
            }
        }
    }
    return true;
}
}  // namespace

int main() {
    if (!predicates() || !work_floor() || !graph_selection() || !selection_fixture() || !boundaries() || !groups() || !union_and_softmax())
        return 1;
    std::printf("cooperative plan: %d checks passed\n", checks);
    return 0;
}
