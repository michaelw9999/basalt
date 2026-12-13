#pragma once

#include "basalt/model/session_check.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <array>
#include <cstring>

namespace basalt::model::session_check_detail {

struct Checkpoint {
    std::vector<uint8_t> bytes;
    std::vector<size_t> shape;
};

inline std::vector<size_t> shape(const core::RunningState& state) {
    std::vector<size_t> out{state.head.size()};
    const auto add = [&](const std::vector<core::DeviceRegion>& regions) {
        out.push_back(regions.size());
        for (const auto& region : regions) out.push_back(region.bytes);
    };
    add(state.regions);
    add(state.peer_regions);
    out.push_back(state.further.size());
    for (const auto& card : state.further) add(card.regions);
    return out;
}

inline Result save(ModelSession& session, int64_t pos, const SessionCheckTransfers& transfers, Checkpoint& checkpoint) {
    core::RunningState state;
    if (Result r = session.running_state(pos, true, state); !r.ok()) return r;
    checkpoint.shape = shape(state);
    checkpoint.bytes.resize(state.bytes());
    if (!state.head.empty()) std::memcpy(checkpoint.bytes.data(), state.head.data(), state.head.size());
    uint8_t empty = 0;
    std::string error;
    if (!transfers.save(state, checkpoint.bytes.empty() ? &empty : checkpoint.bytes.data(), error))
        return {Status::Error, "saving running checkpoint: " + error};
    return {};
}

inline Result restore(ModelSession& session, const std::vector<int32_t>& prompt, const SessionCheckTransfers& transfers,
                      const Checkpoint& checkpoint) {
    const int64_t pos = (int64_t) prompt.size() - 1;
    core::RunningState state;
    if (Result r = session.running_state(pos, false, state); !r.ok()) return r;
    if (shape(state) != checkpoint.shape || state.bytes() != checkpoint.bytes.size())
        return {Status::Error, "copied checkpoint layout differs"};
    const uint8_t empty = 0;
    const uint8_t* bytes = checkpoint.bytes.empty() ? &empty : checkpoint.bytes.data();
    std::string error;
    if (!transfers.restore(state, bytes, error)) return {Status::Error, "restoring running checkpoint: " + error};
    if (Result r = session.running_restored(pos, bytes); !r.ok()) return r;
    return session.set_history(prompt.data(), pos);
}

inline Result read(ModelSession& session, const int32_t* tokens, int count) {
    PrefillRequest request;
    request.tokens = tokens;
    request.n_tokens = request.total_tokens = count;
    request.rows_after = 0;
    const Result result = session.prefill_chunk(request);
    session.end_prompt();
    return result;
}

struct NativeRow {
    int32_t pick = -1;
    std::vector<float> logits;
    std::array<float, kernels::kLogprobStride> probabilities{};
    double denominator = 0;
    bool native = false;
};

Result read_native_row(ModelSession& session, int row, int32_t pick, int64_t vocab, bool allow_logits_only, NativeRow& out);
bool same_native_row(const NativeRow& a, const NativeRow& b, int64_t vocab, double& delta);

}  // namespace basalt::model::session_check_detail
