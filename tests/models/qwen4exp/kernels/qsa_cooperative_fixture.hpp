#pragma once

#include "basalt/core/elastic_array.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/decode/verify/cooperative_plan.hpp"
#include "nvfp4_oracle.hpp"
#include "qsa_cooperative_selection.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace qsa_cooperative {
namespace k = basalt::kernels;
namespace c = basalt::core;
namespace vd = basalt::core::verify_detail;
inline void require(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "cooperative parity: %s\n", what.c_str()); std::exit(1); }
}
inline void cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(status)); std::exit(2); }
}

template <class T> class Device {
public:
    explicit Device(size_t count) : size_(count) {
        cuda(cudaMalloc(&data_, (size_ + 64) * sizeof(T)), "allocate device fixture");
        clear();
    }
    ~Device() { cudaFree(data_); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    T* get() const { return data_; }
    size_t size() const { return size_; }
    void clear(cudaStream_t stream = nullptr) {
        cuda(cudaMemsetAsync(data_, 0xa5, (size_ + 64) * sizeof(T), stream), "clear fixture with canary");
    }
    void put(const std::vector<T>& values) {
        require(values.size() <= size_, "fixture upload exceeds allocation");
        cuda(cudaMemcpy(data_, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice), "upload fixture");
    }
    std::vector<T> read(size_t count = 0) const {
        std::vector<T> values(count ? count : size_);
        require(values.size() <= size_ + 64, "fixture download exceeds allocation");
        cuda(cudaMemcpy(values.data(), data_, values.size() * sizeof(T), cudaMemcpyDeviceToHost), "download fixture");
        return values;
    }
    void guard() const {
        std::array<uint8_t, 64 * sizeof(T)> tail{};
        cuda(cudaMemcpy(tail.data(), data_ + size_, tail.size(), cudaMemcpyDeviceToHost), "download fixture guard");
        require(std::all_of(tail.begin(), tail.end(), [](uint8_t v) { return v == 0xa5; }), "device output crossed its guard");
    }
private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

inline uint32_t noise(uint64_t offset, uint32_t seed) {
    uint64_t x = offset + 0x9e3779b97f4a7c15ull * (seed + 1ull);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return (uint32_t) (x ^ (x >> 31));
}
inline uint16_t half_bits(float value) {
    const __half h = __float2half(value);
    uint16_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}
enum class Encoding { Codes, Scales, Fp4, Floats, Halves };

// The byte recipe records value provenance independently of current physical ownership.
class Pool {
public:
    struct Run { uint64_t begin, end; uint32_t seed; };
    c::ElasticArray memory;
    uint64_t bytes = 0;
    Encoding encoding = Encoding::Codes;
    std::vector<Run> values;

    void open(uint64_t count, Encoding format, uint32_t seed, Pool* source,
              uint64_t shared, c::KvReservoir* reservoir) {
        bytes = count; encoding = format;
        std::string error;
        require(memory.open(bytes, error, 1), "reserve pool: " + error);
        require(!memory.plain(), "fixture requires independent virtual mappings");
        uint64_t prefix = 0;
        if (source) {
            prefix = memory.share_prefix_from(source->memory, std::min(shared, bytes), error);
            require(error.empty(), "share pool: " + error);
            require(memory.data() != source->memory.data(), "physical sharing fixture used equal virtual addresses");
            for (const auto& run : source->values)
                if (run.begin < prefix) values.push_back({run.begin, std::min(run.end, prefix), run.seed});
        }
        require(memory.ensure(bytes, 0, error, nullptr, reservoir), "back pool: " + error);
        fill(prefix, seed);
    }
    uint8_t byte(uint64_t at) const {
        for (auto it = values.rbegin(); it != values.rend(); ++it)
            if (at >= it->begin && at < it->end) return encoded(at, it->seed);
        require(false, "CPU oracle read outside value provenance");
        return 0;
    }
    template <class T> T scalar(uint64_t at) const {
        std::array<uint8_t, sizeof(T)> b{};
        for (size_t j = 0; j < b.size(); ++j) b[j] = byte(at + j);
        T result;
        std::memcpy(&result, b.data(), sizeof(result));
        return result;
    }
    void overwrite(uint64_t offset, uint64_t length, uint32_t seed, c::KvReservoir* reservoir) {
        require(offset <= bytes && length <= bytes - offset, "sentinel write exceeds pool");
        if (!length) return;
        std::string error;
        cuda(cudaDeviceSynchronize(), "drain readers before sentinel COW");
        require(memory.privatize_from(offset, 0, error, nullptr, reservoir), "privatize sentinel: " + error);
        fill(offset, seed, offset + length);
    }
    void remap(Pool& source, uint64_t shared, uint32_t seed, c::KvReservoir* reservoir) {
        std::string error;
        memory.trim(0, reservoir);
        require(memory.backed() == 0, "remap retained old backing");
        const uint64_t prefix = memory.share_prefix_from(source.memory, std::min(shared, bytes), error);
        require(error.empty(), "remap shared prefix: " + error);
        require(memory.ensure(bytes, 0, error, nullptr, reservoir), "reback remapped pool: " + error);
        values.clear();
        for (const auto& run : source.values)
            if (run.begin < prefix) values.push_back({run.begin, std::min(run.end, prefix), run.seed});
        fill(prefix, seed);
    }
    void reset(uint32_t seed, c::KvReservoir* reservoir) {
        std::string error;
        memory.trim(0, reservoir);
        require(memory.backed() == 0, "position-zero reset retained backing");
        require(memory.ensure(bytes, 0, error, nullptr, reservoir), "reback pool: " + error);
        values.clear();
        fill(0, seed);
    }
private:
    uint8_t encoded(uint64_t offset, uint32_t seed) const {
        if (encoding == Encoding::Codes) return (uint8_t) (int8_t) ((int) (noise(offset, seed) % 255) - 127);
        if (encoding == Encoding::Fp4) {
            const uint32_t x = noise(offset, seed);
            return offset % 18 < 2 ? (uint8_t) (0x28 + x % 17) : (uint8_t) x;
        }
        if (encoding == Encoding::Floats) {
            const float value = ((int) (noise(offset / 4, seed) % 513) - 256) / 256.f;
            uint32_t bits;
            std::memcpy(&bits, &value, 4);
            return (uint8_t) (bits >> (8 * (offset % 4)));
        }
        const float value = encoding == Encoding::Scales
            ? (32.f + (float) (noise(offset / 2, seed) % 64)) / 8192.f
            : ((int) (noise(offset / 2, seed) % 513) - 256) / 256.f;
        return (uint8_t) (half_bits(value) >> (8 * (offset % 2)));
    }
    void fill(uint64_t from, uint32_t seed, uint64_t end = 0) {
        if (!end) end = bytes;
        require(from <= end && end <= bytes, "pool fill begins past its allocation");
        std::vector<uint8_t> host(std::min<uint64_t>(end - from, 1u << 20));
        for (uint64_t offset = from; offset < end; offset += host.size()) {
            const size_t n = (size_t) std::min<uint64_t>(host.size(), end - offset);
            for (size_t j = 0; j < n; ++j) host[j] = encoded(offset + j, seed);
            cuda(cudaMemcpy(memory.data() + offset, host.data(), n, cudaMemcpyHostToDevice), "fill physical pool");
        }
        if (from < end) values.push_back({from, end, seed});
    }
};

struct Slot {
    Pool key, value, key_scale, value_scale, index;
    std::unique_ptr<Device<int32_t>> table;
    std::unique_ptr<Device<float>> dead;
    std::vector<int32_t> pages;
    std::vector<float> dead_values;
};

struct Outputs {
    Device<float> scratch, attention, gated, scores;
    Device<uint8_t> q8;
    Outputs(int rows, int heads, size_t scratch_row, int blocks)
        : scratch(scratch_row * rows), attention((size_t) rows * heads * 256),
          gated((size_t) rows * heads * 256), scores((size_t) rows * blocks),
          q8((size_t) rows * heads * 256 / 32 * 36) {}
    void clear(cudaStream_t stream) {
        scratch.clear(stream); attention.clear(stream); gated.clear(stream); scores.clear(stream); q8.clear(stream);
    }
    void guard() const { scratch.guard(); attention.guard(); gated.guard(); scores.guard(); q8.guard(); }
};

class Fixture {
public:
    static constexpr int max_rows = k::kQsaSegMaxRows;
    const int mode, prefix, cells, slot_count, page_mul, tenant, stride, idx_dim = 128;
    const int code_row, page_size = 4, kv_heads = 2, heads = 16, blocks, cap = 2051;
    const size_t scratch_row;
    k::QsaShapes shape{};
    c::KvReservoir reservoir;
    std::vector<std::unique_ptr<Slot>> slots;
    std::vector<k::QsaSegSlot> host_slots;
    std::vector<k::QsaSeg> rows, segments;
    std::vector<k::QsaCoopRow> coop;
    std::vector<vd::CooperativeRow> planner_rows;
    std::vector<int32_t> steps, ids;
    std::vector<float> queries, gates, index_queries;
    Device<k::QsaSegSlot> d_slots;
    Device<k::QsaSeg> d_rows, d_segments;
    Device<k::QsaCoopRow> d_coop;
    Device<int32_t> d_steps, d_ids;
    Device<float> d_queries, d_gates, d_index_queries;
    Outputs baseline, candidate;
    cudaStream_t stream = nullptr;

    Fixture(int storage, int shared_prefix, int count, int groups = 1, bool floor = false, int multiplier = 1, int layer = 0)
        : mode(storage), prefix(shared_prefix), cells((shared_prefix + 1027) / 4 * 4), slot_count(count),
          page_mul(multiplier), tenant(layer), stride(128 * multiplier),
          code_row(storage == 6 ? 144 : storage == 0 ? 512 : 256), blocks(cells / 4 + 1),
          scratch_row(k::qsa_decode_attn_scratch_floats(cap, geometry())),
          d_slots(count), d_rows(max_rows), d_segments(max_rows), d_coop(max_rows),
          d_steps(max_rows * k::kStepCount), d_ids((size_t) max_rows * cap),
          d_queries((size_t) max_rows * heads * 256), d_gates((size_t) max_rows * heads * 512),
          d_index_queries((size_t) max_rows * 4 * idx_dim),
          baseline(max_rows, heads, scratch_row, blocks), candidate(max_rows, heads, scratch_row, blocks) {
        shape = geometry();
        require(tenant >= 0 && tenant < page_mul, "tenant lies outside grouped allocation");
        cuda(cudaStreamCreate(&stream), "create fixture stream");
        if (floor) {
            std::string error;
            const uint64_t granule = c::vmm::granularity();
            require(reservoir.hold(8 * granule, granule, c::vmm_page_source(), error), "hold fixture floor: " + error);
        }
        const uint64_t pool_rows = (uint64_t) cells * kv_heads * page_mul;
        const Encoding codes = mode == 6 ? Encoding::Fp4 : mode == 0 ? Encoding::Halves : Encoding::Codes;
        for (int i = 0; i < slot_count; ++i) {
            auto slot = std::make_unique<Slot>();
            Slot* source = i < groups ? nullptr : slots[i % groups].get();
            const uint32_t seed = 100 + 37 * i;
            slot->key.open(pool_rows * code_row, codes, seed, source ? &source->key : nullptr,
                           (uint64_t) prefix * kv_heads * code_row * page_mul, &reservoir);
            slot->value.open(pool_rows * code_row, codes, seed + 1, source ? &source->value : nullptr,
                             (uint64_t) prefix * kv_heads * code_row * page_mul, &reservoir);
            if (mode == 1) {
                slot->key_scale.open(pool_rows * 8, Encoding::Scales, seed + 2, source ? &source->key_scale : nullptr,
                                     (uint64_t) prefix * kv_heads * 8 * page_mul, &reservoir);
                slot->value_scale.open(pool_rows * 8, Encoding::Scales, seed + 3, source ? &source->value_scale : nullptr,
                                       (uint64_t) prefix * kv_heads * 8 * page_mul, &reservoir);
            }
            slot->index.open((uint64_t) blocks * stride * 4, Encoding::Floats, seed + 4,
                             source ? &source->index : nullptr, (uint64_t) (prefix / 4) * stride * 4, &reservoir);
            slot->pages.resize(cells / page_size);
            for (size_t page = 0; page < slot->pages.size(); ++page) slot->pages[page] = (int) page * page_mul;
            slot->table = std::make_unique<Device<int32_t>>(slot->pages.size());
            slot->table->put(slot->pages);
            slot->dead_values.resize(idx_dim);
            for (int d = 0; d < idx_dim; ++d) slot->dead_values[d] = ((int) (noise(d, seed + 5) % 257) - 128) / 64.f;
            slot->dead = std::make_unique<Device<float>>(idx_dim);
            slot->dead->put(slot->dead_values);
            slots.push_back(std::move(slot));
        }
        publish_slots();
    }
    ~Fixture() { cudaStreamDestroy(stream); }
    static k::QsaShapes geometry() {
        k::QsaShapes s{};
        s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.n_rot = 64;
        s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = 4; s.idx_top_k = 2048; s.page_size = 4;
        return s;
    }
    void publish_slots() {
        host_slots.assign(slot_count, {});
        for (int i = 0; i < slot_count; ++i) {
            if (!slots[i]) continue;
            auto& h = host_slots[i]; auto& sl = *slots[i];
            h.max_cells = cells; h.page_table = sl.table->get(); h.page_mul = page_mul;
            const size_t codes = (size_t) tenant * page_size * kv_heads * code_row;
            const size_t scales = (size_t) tenant * page_size * kv_heads * 8;
            if (mode == 6) { h.k_q4 = sl.key.memory.data() + codes; h.v_q4 = sl.value.memory.data() + codes; h.kv_fp4 = true; }
            else if (mode == 1) {
                h.k_q = reinterpret_cast<int8_t*>(sl.key.memory.data() + codes);
                h.v_q = reinterpret_cast<int8_t*>(sl.value.memory.data() + codes);
                h.k_scale = reinterpret_cast<uint16_t*>(sl.key_scale.memory.data() + scales);
                h.v_scale = reinterpret_cast<uint16_t*>(sl.value_scale.memory.data() + scales);
            } else {
                h.k_pool = reinterpret_cast<uint16_t*>(sl.key.memory.data() + codes);
                h.v_pool = reinterpret_cast<uint16_t*>(sl.value.memory.data() + codes);
            }
            h.pooled = reinterpret_cast<float*>(sl.index.memory.data()) + tenant * idx_dim;
            h.pooled_stride = stride; h.dead = sl.dead->get();
            sl.table->put(sl.pages);
        }
        d_slots.put(host_slots);
    }
    void certificates() {
        std::vector<vd::SharedPrefixBounds> bounds((size_t) slot_count * slot_count);
        const auto common = [&](const Pool& a, const Pool& b, int row_bytes) {
            const uint64_t n = a.memory.shared_prefix_with(b.memory, std::min(a.bytes, b.bytes));
            const uint64_t page = (uint64_t) row_bytes * kv_heads * page_size;
            return (int) (c::backing_prefix_rows(n, tenant * page, page * page_mul, page) * page_size);
        };
        for (int a = 0; a < slot_count; ++a)
            for (int b = a + 1; b < slot_count; ++b) {
                if (!slots[a] || !slots[b]) continue;
                const auto& x = *slots[a]; const auto& y = *slots[b];
                vd::SharedPrefixBounds p;
                p.k_cells = common(x.key, y.key, code_row); p.v_cells = common(x.value, y.value, code_row);
                if (mode == 1) { p.k_scale_cells = common(x.key_scale, y.key_scale, 8); p.v_scale_cells = common(x.value_scale, y.value_scale, 8); }
                const uint64_t index = x.index.memory.shared_prefix_with(y.index.memory, std::min(x.index.bytes, y.index.bytes));
                p.index_blocks = (int) c::backing_prefix_rows(index, (uint64_t) tenant * idx_dim * 4, stride * 4, idx_dim * 4);
                bounds[(size_t) a * slot_count + b] = bounds[(size_t) b * slot_count + a] = p;
            }
        coop.resize(rows.size());
        vd::plan_cooperative_rows(planner_rows.data(), (int) rows.size(), slot_count, bounds.data(), 4, mode == 1 || mode == 6, true, coop.data());
        d_coop.put(coop);
    }
    void window(const std::vector<int>& lengths, int start, int selection = 0, bool reversed = false) {
        rows.clear(); segments.clear(); planner_rows.clear();
        steps.clear(); ids.clear(); queries.clear(); gates.clear(); index_queries.clear();
        std::mt19937 rng(0xc001 + selection);
        for (int j = 0; j < (int) lengths.size(); ++j) {
            const int slot = reversed ? (int) lengths.size() - 1 - j : j;
            require(slot < slot_count && lengths[j] > 0, "invalid window slot or length");
            const int first = (int) rows.size(), len = lengths[j];
            segments.push_back({slot, first, len, 0});
            const int p0 = start + (selection == 0 ? 0 : 7 * (slot % 7));
            require(p0 + len < cells, "window exceeds KV capacity");
            for (int t = 0; t < len; ++t) {
                const int r = (int) rows.size(), pos = p0 + t;
                rows.push_back({slot, first, len, 0}); planner_rows.push_back({slot, t, p0});
                steps.resize((size_t) (r + 1) * k::kStepCount);
                k::qsa_step_fill(steps.data() + r * k::kStepCount, pos, shape);
                const int width = steps[r * k::kStepCount + k::kStepWidth];
                ids.resize((size_t) (r + 1) * cap, -1);
                const auto selected = selection_cells(pos, width, selection, slot, rng);
                require((int) selected.size() == width, "selection width disagrees with step");
                std::copy(selected.begin(), selected.end(), ids.begin() + (size_t) r * cap);
                for (int d = 0; d < heads * 256; ++d) queries.push_back(((int) (noise(d + 8192ull * t, 40 + slot) % 2049) - 1024) / 1024.f);
                for (int d = 0; d < heads * 512; ++d) gates.push_back(((int) (noise(d + 16384ull * t, 70 + slot) % 1025) - 512) / 256.f);
                for (int d = 0; d < 4 * idx_dim; ++d) index_queries.push_back(((int) (noise(d + 1024ull * t, 90 + slot) % 1025) - 512) / 512.f);
            }
        }
        require(rows.size() <= max_rows, "window exceeds descriptor capacity");
        d_rows.put(rows); d_segments.put(segments); d_steps.put(steps); d_ids.put(ids);
        d_queries.put(queries); d_gates.put(gates); d_index_queries.put(index_queries);
        certificates();
    }
    k::QsaSegTable table(bool shared, bool attention = true) const {
        const bool eligible = shared && std::any_of(coop.begin(), coop.end(), [&](const auto& p) {
            return attention ? p.peer >= 0 : p.index_row >= 0;
        });
        return {d_slots.get(), d_rows.get(), d_segments.get(), (int) rows.size(), (int) segments.size(), eligible ? d_coop.get() : nullptr};
    }
    void attention(bool shared, Outputs& out) const {
        k::qsa_dec_attn_seg(d_queries.get(), table(shared), mode, d_ids.get(), d_steps.get(), cap, shape,
                          out.scratch.get(), out.attention.get(), (int) rows.size(), stream,
                          d_gates.get(), out.gated.get(), out.q8.get(), mode == 6);
    }
    void indexer(bool shared, Outputs& out) const {
        k::qsa_block_scores_seg(table(shared, false), d_index_queries.get(), d_steps.get(), (int) rows.size(), blocks,
                                shape, out.scores.get(), stream, false);
    }
    void both(bool shared, Outputs& out) const { attention(shared, out); indexer(shared, out); }
};
}  // namespace qsa_cooperative
