#include "basalt/model/session_check.hpp"
#include "session_check_internal.hpp"

#include <algorithm>
#include <array>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace basalt::model {
namespace {
using namespace session_check_detail;

struct Phase {
    int64_t pos = 0;
    int kept = 1;
    std::vector<int32_t> tokens;
    std::vector<NativeRow> expected;
};

struct Case {
    int slot = 0;
    std::array<Phase, 3> phases;
};

Result emit(const SessionCheckRows& output, const NativeRow& native, const Phase& plan, int round, int phase,
            int slot, int row, int64_t vocab, bool batched) {
    if (!output.capture) return {};
    const SessionCheckRow view{round, phase, slot, row, plan.pos + row, vocab, plan.tokens[(size_t) row], native.pick,
                               batched, native.logits.data(), native.probabilities.data(), 2 + 2 * (int) std::min<int64_t>(5, vocab)};
    return output.capture(output.context, view);
}

Result restore_checked(ModelSession& session, const std::vector<int32_t>& prompt, const SessionCheckTransfers& transfers,
                       const Checkpoint& checkpoint) {
    if (Result r = restore(session, prompt, transfers, checkpoint); !r.ok()) return r;
    Checkpoint actual;
    if (Result r = save(session, (int64_t) prompt.size() - 1, transfers, actual); !r.ok()) return r;
    if (actual.shape != checkpoint.shape || actual.bytes != checkpoint.bytes)
        return {Status::Error, "copied running checkpoint differs"};
    return {};
}

int32_t sentinel(int32_t anchor, int slot, int round, int phase, int row, int64_t vocab) {
    return (int32_t) (((int64_t) anchor + 1 + slot + (int64_t) round * 37 + phase * 11 + row * 7) % vocab);
}

std::vector<int> widths(ModelSession* const* sessions, const std::vector<int>& group, int capacity, int round, int phase) {
    std::vector<int> result(group.size(), 1);
    int left = capacity - (int) group.size();
    for (int pass = 1; pass < 3 && left > 0; ++pass) {
        for (size_t k = 0; k < group.size() && left > 0; ++k) {
            const size_t at = (k + (size_t) round) % group.size();
            const int slot = group[at];
            const int want = std::min({1 + (slot % 3 + phase + round % 3) % 3, sessions[slot]->max_verify_window(),
                                       sessions[0]->max_verify_window()});
            if (result[at] < want) { ++result[at]; --left; }
        }
    }
    return result;
}

Result reference(ModelSession& source, Case& item, const std::vector<int32_t>& prompt, const SessionCheckTransfers& transfers,
                 const Checkpoint& checkpoint, int64_t vocab, int round, const SessionCheckRows& output) {
    if (Result r = restore_checked(source, prompt, transfers, checkpoint); !r.ok()) return r;
    for (int phase = 0; phase < 3; ++phase) {
        Phase& plan = item.phases[(size_t) phase];
        if (phase > 0) {
            const Phase& before = item.phases[(size_t) phase - 1];
            plan.pos = before.pos + before.kept;
            plan.tokens[0] = before.expected[(size_t) before.kept - 1].pick;
        }
        std::vector<int32_t> picks(plan.tokens.size(), -1);
        int32_t last = -1;
        DecodeRequest request;
        request.tokens = plan.tokens.data();
        request.n_tokens = (int) plan.tokens.size();
        request.pos = plan.pos;
        request.row_tokens = picks.data();
        request.next_token = &last;
        if (Result r = source.round_begin(1); !r.ok()) return r;
        if (Result r = source.decode_window(request); !r.ok()) return r;
        if (last != picks.back()) return {Status::Error, "solo window last pick differs from its row pick"};
        plan.expected.resize(plan.tokens.size());
        for (size_t row = 0; row < picks.size(); ++row) {
            if (Result r = read_native_row(source, (int) row, picks[row], vocab, false, plan.expected[row]); !r.ok()) return r;
            if (Result r = emit(output, plan.expected[row], plan, round, phase, item.slot, (int) row, vocab, false); !r.ok()) return r;
        }
        ModelSession* session = &source;
        if (Result r = source.decode_kept(&session, &plan.kept, 1); !r.ok()) return r;
    }
    return {};
}

Result batch(ModelSession* const* sessions, std::vector<Case>& cases, int phase, int64_t vocab, SessionSharedBatchCheck& out,
             int round, const SessionCheckRows& output) {
    std::vector<ModelSession*> peers;
    std::vector<DecodeRequest> requests(cases.size());
    std::vector<std::vector<int32_t>> picks(cases.size());
    std::vector<int32_t> last(cases.size(), -1);
    std::vector<int> kept;
    for (size_t i = 0; i < cases.size(); ++i) {
        Phase& plan = cases[i].phases[(size_t) phase];
        peers.push_back(sessions[cases[i].slot]);
        kept.push_back(plan.kept);
        picks[i].assign(plan.tokens.size(), -1);
        DecodeRequest& request = requests[i];
        request.tokens = plan.tokens.data();
        request.n_tokens = (int) plan.tokens.size();
        request.pos = plan.pos;
        request.row_tokens = picks[i].data();
        request.next_token = &last[i];
    }
    if (Result r = peers[0]->round_begin((int) peers.size()); !r.ok()) return r;
    if (Result r = peers[0]->decode_batch(peers.data(), requests.data(), (int) peers.size()); !r.ok()) return r;
    for (size_t i = 0; i < cases.size(); ++i) {
        Phase& plan = cases[i].phases[(size_t) phase];
        if (last[i] != picks[i].back()) return {Status::Error, "batch window last pick differs from its row pick"};
        for (size_t row = 0; row < picks[i].size(); ++row) {
            NativeRow actual;
            if (Result r = read_native_row(*peers[i], (int) row, picks[i][row], vocab, false, actual); !r.ok()) return r;
            double delta = 0;
            const bool same = same_native_row(plan.expected[row], actual, vocab, delta);
            out.max_logprob_delta = std::max(out.max_logprob_delta, delta);
            if (!same)
                return {Status::Error, "shared batch slot " + std::to_string(cases[i].slot) + " phase " + std::to_string(phase) +
                                      " at " + std::to_string(plan.pos + (int64_t) row) +
                                      ": greedy picks, logits or native log probabilities differ"};
            if (Result r = emit(output, actual, plan, round, phase, cases[i].slot, (int) row, vocab, true); !r.ok()) return r;
        }
    }
    // Every session's head rows are copied before a commit can replace a shared output buffer.
    if (Result r = peers[0]->decode_kept(peers.data(), kept.data(), (int) peers.size()); !r.ok()) return r;
    ++out.windows;
    for (const auto& plan : picks) out.rows += (int64_t) plan.size();
    return {};
}

Result group_check(ModelSession* const* sessions, const std::vector<int>& group, const std::vector<int32_t>& prompt, int round,
                   int capacity, int64_t vocab, const SessionCheckTransfers& transfers, const Checkpoint& checkpoint,
                   SessionSharedBatchCheck& out, const SessionCheckRows& output) {
    const int64_t pos = (int64_t) prompt.size() - 1;
    const auto tails = widths(sessions, group, capacity, round, 0);
    const auto windows = widths(sessions, group, capacity, round, 1);
    std::vector<Case> cases(group.size());
    ModelSession& source = *sessions[0];
    for (size_t i = 0; i < group.size(); ++i) {
        Case& item = cases[i];
        item.slot = group[i];
        for (int phase = 0; phase < 3; ++phase) {
            Phase& plan = item.phases[(size_t) phase];
            const int rows = phase == 0 ? tails[i] : phase == 1 ? windows[i] : 1;
            plan.pos = pos;
            plan.kept = phase == 1 ? 1 + (item.slot % rows + round % rows) % rows : rows;
            for (int row = 0; row < rows; ++row) plan.tokens.push_back(sentinel(prompt.back(), item.slot, round, phase, row, vocab));
        }
        // All references come from the original prefix; a faulty copy cannot contaminate both sides of the comparison.
        if (Result r = reference(source, item, prompt, transfers, checkpoint, vocab, round, output); !r.ok()) return r;
    }
    for (const int slot : group) {
        if (slot == 0) continue;
        ModelSession& destination = *sessions[slot];
        const int32_t dirty = sentinel(prompt.back(), slot, round, 3, 0, vocab);
        if (Result r = read(destination, &dirty, 1); !r.ok()) return r;
        if (!destination.can_copy_cells_from(source, pos)) return {Status::Refused, "shared batch checkpoint cells are not copyable"};
        if (Result r = destination.copy_cells_from(source, pos); !r.ok()) return r;
        if (Result r = destination.kv_back(pos + 7); !r.ok()) return r;
        if (Result r = restore_checked(destination, prompt, transfers, checkpoint); !r.ok()) return r;
        ++out.copies;
    }
    if (std::find(group.begin(), group.end(), 0) != group.end())
        if (Result r = restore_checked(source, prompt, transfers, checkpoint); !r.ok()) return r;
    const int64_t before = out.rows;
    for (int phase = 0; phase < 3; ++phase)
        if (Result r = batch(sessions, cases, phase, vocab, out, round, output); !r.ok()) return r;
    out.report += "shared batch round " + std::to_string(round) + " slots";
    for (const int slot : group) out.report += " " + std::to_string(slot);
    out.report += ": " + std::to_string(out.rows - before) + " rows identical\n";
    return {};
}
}  // namespace

std::string SessionSharedBatchCheck::summary() const {
    if (!supported) return "shared batch check: not run (" + unsupported + ")\n";
    std::ostringstream text;
    text << "shared batch check: " << copies << " copies, " << windows << " batch windows, " << rows
         << " greedy/logit/native-logprob rows identical, max |d_logprob|=" << std::setprecision(17) << max_logprob_delta
         << ": PASSED\n";
    return text.str();
}

Result check_session_shared_batch(ModelSession* const* sessions, int n, const std::vector<int32_t>& prompt, int steps,
                                  int64_t vocab, const SessionCheckTransfers& transfers, SessionSharedBatchCheck& out,
                                  const SessionCheckRows& rows) {
    out = {};
    if (!sessions || n < 2 || prompt.size() < 2 || prompt.size() > INT32_MAX || steps <= 0 || vocab <= 0 || vocab > INT32_MAX)
        return {Status::Error, "invalid shared batch check"};
    int capacity = INT32_MAX;
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]) return {Status::Error, "missing session in shared batch check"};
        for (int j = 0; j < i; ++j)
            if (sessions[i] == sessions[j]) return {Status::Error, "duplicate session in shared batch check"};
    }
    for (const int32_t token : prompt)
        if (token < 0 || token >= vocab) return {Status::Error, "invalid prompt token in shared batch check"};
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]->copies_cells()) { out.unsupported = "this mode cannot copy positional cells"; return {}; }
        if (sessions[i]->batch_rows() < 2 || sessions[i]->batch_capacity() < 2 || sessions[i]->max_verify_window() < 1) {
            out.unsupported = "this mode cannot batch two session windows";
            return {};
        }
        capacity = std::min(capacity, sessions[i]->batch_capacity());
    }
    if (!transfers.save || !transfers.restore) return {Status::Error, "missing running-state transfers in shared batch check"};
    out.supported = true;
    const int64_t pos = (int64_t) prompt.size() - 1;
    for (int i = 0; i < n; ++i) {
        if (Result r = sessions[i]->kv_back(i == 0 ? pos + 7 : 1); !r.ok()) return r;
        if (Result r = sessions[i]->prepare(); !r.ok()) return r;
    }
    ModelSession& source = *sessions[0];
    if (Result r = read(source, prompt.data(), (int) pos); !r.ok()) return r;
    if (Result r = source.set_history(prompt.data(), pos); !r.ok()) return r;
    Checkpoint checkpoint;
    if (Result r = save(source, pos, transfers, checkpoint); !r.ok()) return r;
    std::vector<int> order((size_t) n);
    for (int round = 0; round < steps; ++round) {
        std::iota(order.begin(), order.end(), 0);
        std::rotate(order.begin(), order.begin() + round % n, order.end());
        if (round % 2) std::reverse(order.begin(), order.end());
        const int limit = round % 3 == 2 ? 2 : std::min(n, capacity);
        for (int at = 0; at < n;) {
            const int count = std::min(limit, n - at);
            // An odd final slot joins the preceding slot so every call still exercises batching.
            const int begin = count == 1 ? at - 1 : at;
            std::vector<int> group(order.begin() + begin, order.begin() + at + count);
            if (Result r = group_check(sessions, group, prompt, round, capacity, vocab, transfers, checkpoint, out, rows); !r.ok()) return r;
            at += count;
        }
    }
    return {};
}

}  // namespace basalt::model
