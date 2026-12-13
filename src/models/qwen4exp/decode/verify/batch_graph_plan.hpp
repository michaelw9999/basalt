#pragma once

#include <cstdint>

namespace basalt::core::verify_detail {

struct BatchGraphChoice {
    bool ready = false;
    uint32_t sharing = 0;
};

// A pipelined window can only replay graphs already held, including both commits.
inline constexpr BatchGraphChoice choose_held_batch_graph(uint32_t wanted, bool shared_window,
                                                         bool ordinary_window, bool side_commit, bool gdn_commit) {
    if (!side_commit || !gdn_commit) return {};
    if (shared_window) return {true, wanted};
    if (ordinary_window) return {true, 0};
    return {};
}

}  // namespace basalt::core::verify_detail
