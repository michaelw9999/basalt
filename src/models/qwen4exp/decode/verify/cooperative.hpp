#pragma once

#include "cooperative_plan.hpp"
#include "basalt/core/backing_prefix.hpp"

#include <array>
#include <vector>

namespace basalt::core {

struct QsaCooperativeState {
    using Row = basalt::kernels::QsaCoopRow;
    Row* host = nullptr;
    Row* mapped = nullptr;
    Row* device = nullptr;
    int slots = 0, layers = 0, capacity = 0;
    std::vector<std::array<BackingPrefixCache, 5>> cache;
    std::vector<verify_detail::SharedPrefixBounds> bounds;
    std::vector<verify_detail::CooperativeRow> rows;
    ~QsaCooperativeState();
};

}  // namespace basalt::core
