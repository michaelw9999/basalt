// Cached physical-prefix certificates do not retain the pages they describe.
#pragma once

#include <atomic>
#include <cstdint>
#include <limits>

namespace basalt::core {

namespace backing_detail {
inline uint64_t next_epoch(std::atomic<uint64_t>& sequence) {
    uint64_t next = sequence.load(std::memory_order_relaxed);
    while (next != std::numeric_limits<uint64_t>::max()) {
        if (sequence.compare_exchange_weak(next, next + 1, std::memory_order_relaxed)) return next;
    }
    return 0;
}
inline std::atomic<uint64_t> epoch_sequence{1};
}  // namespace backing_detail

// A new lifetime and every remapping get different certificates, even at a reused host address.
class BackingEpoch {
public:
    BackingEpoch() : value_(backing_detail::next_epoch(backing_detail::epoch_sequence)) {}
    BackingEpoch(const BackingEpoch&) = delete;
    BackingEpoch& operator=(const BackingEpoch&) = delete;
    uint64_t value() const { return value_; }
    void invalidate() { value_ = backing_detail::next_epoch(backing_detail::epoch_sequence); }

private:
    uint64_t value_;
};

struct BackingPrefixCache {
    bool get(uint64_t left, uint64_t right, uint64_t& bytes) const {
        bytes = 0;
        if (!left || !right || left != left_ || right != right_) return false;
        bytes = bytes_;
        return true;
    }
    void put(uint64_t left, uint64_t right, uint64_t bytes) {
        left_ = left;
        right_ = right;
        bytes_ = bytes;
    }
    void clear() { left_ = right_ = bytes_ = 0; }

private:
    uint64_t left_ = 0, right_ = 0, bytes_ = 0;
};

// Complete strided rows wholly inside a shared byte prefix, including a tenant's initial offset.
inline uint64_t backing_prefix_rows(uint64_t bytes, uint64_t offset, uint64_t stride, uint64_t row_bytes) {
    if (!stride || !row_bytes || row_bytes > stride || offset >= bytes || row_bytes > bytes - offset) return 0;
    return 1 + (bytes - offset - row_bytes) / stride;
}

}  // namespace basalt::core
