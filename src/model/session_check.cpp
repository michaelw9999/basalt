#include "basalt/model/session_check.hpp"
#include "session_check_internal.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace basalt::model {
using namespace session_check_detail;

std::string SessionCopyCheck::summary() const {
    if (!supported) return "session copy check: not run (this mode cannot copy positional cells)\n";
    std::ostringstream text;
    text << "session copy check: " << copies << " copies, " << rows
         << " greedy/logit/native-logprob rows identical, max |d_logprob|=" << std::setprecision(17) << max_logprob_delta
         << ": PASSED\n";
    return text.str();
}

Result check_session_copy(ModelSession* const* sessions, int n, const std::vector<int32_t>& prompt, int steps,
                          int64_t vocab, const SessionCheckTransfers& transfers, SessionCopyCheck& out) {
    out = {};
    if (!sessions || n < 2 || prompt.size() < 2 || prompt.size() > INT32_MAX || steps <= 0 || vocab <= 0 || vocab > INT32_MAX)
        return {Status::Error, "invalid session copy check"};
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]) return {Status::Error, "missing session in copy check"};
        for (int j = 0; j < i; ++j)
            if (sessions[i] == sessions[j]) return {Status::Error, "duplicate session in copy check"};
    }
    for (const int32_t token : prompt)
        if (token < 0 || token >= vocab) return {Status::Error, "invalid prompt token in copy check"};
    if (!sessions[0]->copies_cells()) return {};
    out.supported = true;
    if (!transfers.save || !transfers.restore) return {Status::Error, "missing running-state transfers in copy check"};
    const int64_t pos = (int64_t) prompt.size() - 1;
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]->copies_cells()) return {Status::Error, "inconsistent positional copy support"};
        if (Result r = sessions[i]->kv_back(i == 0 ? pos + steps : std::min<int64_t>(pos, 32)); !r.ok()) return r;
        if (Result r = sessions[i]->prepare(); !r.ok()) return r;
    }
    ModelSession& source = *sessions[0];
    if (Result r = read(source, prompt.data(), (int) pos); !r.ok()) return r;
    if (Result r = source.set_history(prompt.data(), pos); !r.ok()) return r;
    Checkpoint checkpoint;
    if (Result r = save(source, pos, transfers, checkpoint); !r.ok()) return r;
    std::vector<int32_t> other(prompt.begin(), prompt.begin() + (ptrdiff_t) std::min<int64_t>(pos, 32));
    for (int32_t& token : other) token = (int32_t) (((int64_t) token + 1) % vocab);
    for (int i = 1; i < n; ++i) {
        ModelSession& destination = *sessions[i];
        if (Result r = read(destination, other.data(), (int) other.size()); !r.ok()) return r;
        if (Result r = restore(source, prompt, transfers, checkpoint); !r.ok()) return r;
        for (const bool advanced : {false, true}) {
            const std::string where = "session copy " + std::string(advanced ? "advanced" : "current") +
                                      " source to slot " + std::to_string(i);
            const auto explain = [&](Result result) { result.message = where + ": " + result.message; return result; };
            if (!destination.can_copy_cells_from(source, pos))
                return {Status::Refused, where + ": checkpoint cells are not copyable"};
            if (Result r = destination.copy_cells_from(source, pos); !r.ok()) return explain(r);
            if (Result r = destination.kv_back(pos + steps); !r.ok()) return explain(r);
            if (Result r = restore(destination, prompt, transfers, checkpoint); !r.ok()) return explain(r);
            Checkpoint restored;
            if (Result r = save(destination, pos, transfers, restored); !r.ok()) return explain(r);
            if (restored.shape != checkpoint.shape || restored.bytes != checkpoint.bytes)
                return {Status::Error, where + ": copied running checkpoint differs"};
            if (Result r = restore(source, prompt, transfers, checkpoint); !r.ok()) return explain(r);
            double delta = 0;
            std::string error;
            const bool same = same_continuation(source, destination, prompt.back(), pos, steps, vocab, error, false, &delta);
            out.max_logprob_delta = std::max(out.max_logprob_delta, delta);
            if (!same) return {Status::Error, where + ": " + error};
            ++out.copies;
            out.rows += steps;
            out.report += where + ": " + std::to_string(steps) + " rows identical\n";
        }
    }
    return {};
}

}  // namespace basalt::model
