#include "basalt/model/session_check.hpp"
#include "session_check_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace basalt::model::session_check_detail {

Result read_native_row(ModelSession& session, int row, int32_t pick, int64_t vocab, bool allow_logits_only, NativeRow& out) {
    if (row < 0 || vocab <= 0 || vocab > INT32_MAX || pick < 0 || pick >= vocab)
        return {Status::Error, "invalid continuation pick"};
    out.pick = pick;
    out.logits.assign((size_t) vocab, std::numeric_limits<float>::quiet_NaN());
    if (Result r = session.copy_logits(row, out.logits.data()); !r.ok()) return r;
    out.probabilities.fill(std::numeric_limits<float>::quiet_NaN());
    const int top = (int) std::min<int64_t>(5, vocab);
    const Result probabilities_result = session.row_logprobs(row, 1, &pick, top, out.probabilities.data());
    out.native = probabilities_result.ok();
    if (!out.native && !(allow_logits_only && probabilities_result.status == Status::NotImplemented)) return probabilities_result;
    const float high = *std::max_element(out.logits.begin(), out.logits.end());
    if (!std::isfinite(high)) return {Status::Error, "nonfinite continuation logits"};
    double sum = 0;
    for (const float value : out.logits) {
        if (std::isnan(value) || value == std::numeric_limits<float>::infinity())
            return {Status::Error, "nonfinite continuation logits"};
        sum += std::exp((double) value - high);
    }
    out.denominator = high + std::log(sum);
    if (out.native) {
        int32_t ids[5]{};
        for (int j = 0; j < 2 + 2 * top; ++j) {
            if (j >= 2 && j % 2 == 0) {
                const int at = (j - 2) / 2;
                std::memcpy(ids + at, out.probabilities.data() + j, sizeof(int32_t));
                if (ids[at] < 0 || ids[at] >= vocab) return {Status::Error, "invalid native logprob token"};
                for (int k = 0; k < at; ++k)
                    if (ids[at] == ids[k]) return {Status::Error, "duplicate native logprob token"};
            } else if (std::isnan(out.probabilities[(size_t) j]) ||
                       out.probabilities[(size_t) j] == std::numeric_limits<float>::infinity() ||
                       (j == 1 && !std::isfinite(out.probabilities[(size_t) j]))) {
                return {Status::Error, "nonfinite native logprob"};
            }
        }
    }
    return {};
}

bool same_native_row(const NativeRow& a, const NativeRow& b, int64_t vocab, double& delta) {
    delta = 0;
    for (int64_t v = 0; v < vocab; ++v) {
        const float x = a.logits[(size_t) v], y = b.logits[(size_t) v];
        if (x == -std::numeric_limits<float>::infinity() && y == x) continue;
        delta = std::max(delta, std::abs(((double) x - a.denominator) - ((double) y - b.denominator)));
    }
    const int fields = 2 + 2 * (int) std::min<int64_t>(5, vocab);
    if (a.native && b.native) {
        for (int j = 0; j < fields; ++j) {
            if (j >= 2 && j % 2 == 0) continue;
            const float x = a.probabilities[(size_t) j], y = b.probabilities[(size_t) j];
            if (x != y) delta = std::max(delta, std::abs((double) x - y));
        }
    }
    return a.pick == b.pick && std::memcmp(a.logits.data(), b.logits.data(), (size_t) vocab * sizeof(float)) == 0 &&
           a.native == b.native && (!a.native || std::memcmp(a.probabilities.data(), b.probabilities.data(), (size_t) fields * sizeof(float)) == 0);
}

}  // namespace basalt::model::session_check_detail

namespace basalt::model {

bool same_continuation(ModelSession& a, ModelSession& b, int32_t token, int64_t pos, int rows, int64_t vocab,
                       std::string& error, bool allow_logits_only, double* max_logprob_delta, int32_t* next_token) {
    if (max_logprob_delta) *max_logprob_delta = 0;
    if (&a == &b || vocab <= 0 || vocab > INT32_MAX || token < 0 || token >= vocab || pos < 0 || rows <= 0 ||
        pos > INT64_MAX - rows) {
        error = "invalid continuation comparison";
        return false;
    }
    session_check_detail::NativeRow native[2];
    ModelSession* sessions[2] = {&a, &b};
    const auto fail = [&](const Result& r) { error = r.message; return false; };
    for (int row = 0; row < rows; ++row) {
        for (int i = 0; i < 2; ++i) {
            int32_t next = -1;
            DecodeRequest request;
            request.tokens = &token;
            request.n_tokens = 1;
            request.pos = pos + row;
            request.next_token = &next;
            if (Result r = sessions[i]->decode_window(request); !r.ok()) return fail(r);
            if (Result r = session_check_detail::read_native_row(*sessions[i], 0, next, vocab, allow_logits_only, native[i]); !r.ok())
                return fail(r);
            const int kept = 1;
            if (Result r = sessions[i]->decode_kept(sessions + i, &kept, 1); !r.ok()) return fail(r);
        }
        double delta = 0;
        const bool same = session_check_detail::same_native_row(native[0], native[1], vocab, delta);
        if (max_logprob_delta) *max_logprob_delta = std::max(*max_logprob_delta, delta);
        if (!same) {
            error = "copied continuation tokens, logits or native log probabilities differ at " + std::to_string(pos + row);
            return false;
        }
        token = native[0].pick;
    }
    if (next_token) *next_token = token;
    return true;
}

}  // namespace basalt::model
