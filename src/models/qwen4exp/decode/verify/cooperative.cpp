#include "cooperative.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <limits>

namespace basalt::core {
using namespace verify_detail;

QsaCooperativeState::~QsaCooperativeState() {
    if (host) cudaFreeHost(host);
}

namespace {

// Grouped layers have identical tenant offsets but different virtual bases in each session.
uint64_t certified_rows(const QsaState& a, const QsaState& b, const void* ap, const void* bp,
                        uint64_t stride, uint64_t row_bytes, BackingPrefixCache& cache) {
    if (!ap || !bp || !stride || !row_bytes) return 0;
    const KvArena* left[2] = {a.kv_group, a.kv_arena};
    const KvArena* right[2] = {b.kv_group, b.kv_arena};
    for (int i = 0; i < 2; ++i) {
        if (!left[i] || !right[i]) continue;
        uint64_t offset = 0;
        const uint64_t bytes = left[i]->shared_prefix_for_ptr(*right[i], ap, bp, offset, &cache);
        if (bytes) return backing_prefix_rows(bytes, offset, stride, row_bytes);
    }
    return 0;
}

SharedPrefixBounds shared_bounds(const QsaState& a, const QsaState& b, const basalt::kernels::QsaShapes& shape,
                                 std::array<BackingPrefixCache, 5>& cache, bool attention_bounds) {
    SharedPrefixBounds out;
    if (a.kv_mode != 0 || b.kv_mode != 0 || a.map.ctl || b.map.ctl ||
        a.page_mul <= 0 || a.page_mul != b.page_mul || !a.page_table || !b.page_table ||
        a.kv_int8 != b.kv_int8 || a.kv_q4 != b.kv_q4 || a.kv_fp4 != b.kv_fp4 ||
        a.kv_rot != b.kv_rot || a.kv_hybrid != b.kv_hybrid || a.kv_k8v5 != b.kv_k8v5 ||
        shape.page_size <= 0 || shape.n_head_kv <= 0 || shape.head_dim <= 0) return out;
    const auto cells = [&](const void* ap, const void* bp, uint64_t bytes, int buffer) {
        const uint64_t rows = (uint64_t) shape.n_head_kv * (uint64_t) shape.page_size;
        if (!bytes || rows > UINT64_MAX / bytes) return int32_t{0};
        const uint64_t page = rows * bytes;
        if ((uint64_t) a.page_mul > UINT64_MAX / page) return int32_t{0};
        const uint64_t pages = certified_rows(a, b, ap, bp, page * (uint64_t) a.page_mul, page, cache[(size_t) buffer]);
        const uint64_t cap = (uint64_t) std::max<int64_t>(0, std::min<int64_t>({a.max_cells, b.max_cells, INT32_MAX}));
        return (int32_t) (std::min(pages, cap / (uint64_t) shape.page_size) * (uint64_t) shape.page_size);
    };
    if (attention_bounds) {
        if (a.kv_int8 && !a.kv_q4 && !a.kv_hybrid && !a.kv_k8v5) {
            out.k_cells = cells(a.k_q, b.k_q, (uint64_t) shape.head_dim, 0);
            out.v_cells = cells(a.v_q, b.v_q, (uint64_t) shape.head_dim, 1);
            const uint64_t scales = (uint64_t) (shape.head_dim / basalt::kernels::KV_Q8_GROUP) * sizeof(uint16_t);
            out.k_scale_cells = cells(a.k_scale, b.k_scale, scales, 2);
            out.v_scale_cells = cells(a.v_scale, b.v_scale, scales, 3);
        } else if (a.kv_q4 && a.kv_fp4 && a.kv_rot && !a.kv_hybrid && !a.kv_k8v5) {
            const uint64_t row = (uint64_t) (shape.head_dim / basalt::kernels::QK4_0) * sizeof(basalt::kernels::block_q4_0);
            out.k_cells = cells(a.k_q4, b.k_q4, row, 0);
            out.v_cells = cells(a.v_q4, b.v_q4, row, 1);
        }
    }
    if (shape.idx_dim > 0 && a.idx_pooled_stride == b.idx_pooled_stride && a.idx_pooled_stride >= shape.idx_dim) {
        const uint64_t stride = (uint64_t) a.idx_pooled_stride * sizeof(float);
        const uint64_t bytes = (uint64_t) shape.idx_dim * sizeof(float);
        const uint64_t blocks = certified_rows(a, b, a.idx_pooled, b.idx_pooled, stride, bytes, cache[4]);
        out.index_blocks = (int32_t) std::min<uint64_t>(blocks, INT32_MAX);
    }
    return out;
}

}  // namespace

bool Verifier::init_cooperative(void* storage, int slots, int layers, std::string& err) {
    cooperative_mask_ = 0;
    cooperative_.reset();
    if (slots < 2 || layers < 1 || layers > basalt::kernels::kQsaCommitMaxLayers) return true;
    auto state = std::make_unique<QsaCooperativeState>();
    state->slots = slots;
    state->layers = layers;
    state->capacity = max_t_;
    state->device = static_cast<QsaCooperativeState::Row*>(storage);
    const size_t count = (size_t) layers * (size_t) max_t_;
    if (!mapped(count * sizeof(QsaCooperativeState::Row), (void**) &state->host, (void**) &state->mapped)) {
        err = "verify: the shared-prefix table staging failed";
        return false;
    }
    std::fill_n(state->host, count, QsaCooperativeState::Row{});
    state->cache.resize((size_t) layers * (size_t) slots * (size_t) slots);
    state->bounds.resize((size_t) slots * (size_t) slots);
    state->rows.resize((size_t) max_t_);
    cooperative_ = std::move(state);
    return true;
}

void Verifier::stage_cooperative(const int* slots, const int* lens, int segments, const int64_t* pos) {
    cooperative_mask_ = 0;
    if (!cooperative_) return;
    auto& state = *cooperative_;
    std::fill_n(state.host, (size_t) state.layers * (size_t) state.capacity, QsaCooperativeState::Row{});
    if (segments < 2) return;
    int count = 0;
    for (int i = 0; i < segments; ++i) {
        const int n = lens ? lens[i] : 1;
        for (int j = 0; j < n; ++j) state.rows[(size_t) count++] = {slots[i], j, pos[i]};
    }
    const auto shape = shapes_of(*g_);
    const size_t pairs = (size_t) state.slots * (size_t) state.slots;
    int qi = 0;
    for (int64_t layer = 0; layer < le_; ++layer) {
        if (!is_qsa_layer(*g_, layer)) continue;
        const int ordinal = qi++;
        if (layer < lb_) continue;
        const bool attention = shape.head_dim == 256 && shape.n_head_kv > 0 && shape.n_head == 8 * shape.n_head_kv;
        const bool indexer = shape.idx_dim == 128;
        std::fill(state.bounds.begin(), state.bounds.end(), SharedPrefixBounds{});
        for (int i = 0; i < segments; ++i) {
            const int a = slots[i];
            const QsaState& sa = slots_[(size_t) a]->qsa_states[ordinal];
            for (int j = i + 1; j < segments; ++j) {
                const int b = slots[j];
                const QsaState& sb = slots_[(size_t) b]->qsa_states[ordinal];
                // Canonical direction keeps a reordered batch on the same certificate cache entry.
                const int lo = std::min(a, b), hi = std::max(a, b);
                auto& cache = state.cache[(size_t) ordinal * pairs + (size_t) lo * (size_t) state.slots + (size_t) hi];
                const auto bounds = a == lo ? shared_bounds(sa, sb, shape, cache, attention)
                                            : shared_bounds(sb, sa, shape, cache, attention);
                state.bounds[(size_t) a * (size_t) state.slots + (size_t) b] = bounds;
                state.bounds[(size_t) b * (size_t) state.slots + (size_t) a] = bounds;
            }
        }
        const unsigned kinds = plan_cooperative_rows(state.rows.data(), count, state.slots, state.bounds.data(),
            (int) shape.idx_block, attention, indexer, state.host + (size_t) ordinal * (size_t) state.capacity);
        if (kinds & CooperateAttention) cooperative_mask_ |= uint32_t{1} << ordinal;
        if (kinds & CooperateIndexer) cooperative_mask_ |= uint32_t{1} << (16 + ordinal);
    }
}

const basalt::kernels::QsaCoopRow* Verifier::cooperative_rows(int layer, bool attention) const {
    if (!cooperative_ || layer < 0 || layer >= cooperative_->layers) return nullptr;
    const unsigned bit = (unsigned) layer + (attention ? 0u : 16u);
    return cooperative_mask_ & (uint32_t{1} << bit)
        ? cooperative_->device + (size_t) layer * (size_t) cooperative_->capacity : nullptr;
}

void Verifier::copy_cooperative_inputs(int rows, void* stream) {
    if (!cooperative_ || !cooperative_mask_) return;
    auto& state = *cooperative_;
    static_assert(sizeof(QsaCooperativeState::Row) % sizeof(int32_t) == 0, "shared-prefix staging is word aligned");
    const int64_t words = (int64_t) rows * (int64_t) (sizeof(QsaCooperativeState::Row) / sizeof(int32_t));
    for (int layer = 0; layer < state.layers; ++layer) {
        if (!(cooperative_mask_ & ((uint32_t{1} << layer) | (uint32_t{1} << (16 + layer))))) continue;
        const size_t at = (size_t) layer * (size_t) state.capacity;
        basalt::kernels::copy_i32_from_mapped(reinterpret_cast<int32_t*>(state.device + at),
            reinterpret_cast<const int32_t*>(state.mapped + at), words, stream);
    }
}

}  // namespace basalt::core
