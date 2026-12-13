// Shared-prefix diagnostics over host sessions with private history and one overwritten batch head.
#include "basalt/model/session_check.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>

namespace {
using namespace basalt;
using namespace basalt::model;

constexpr int kVocab = 32;
constexpr int64_t kPrefix = 63;
int checks = 0, failures = 0;
void check(bool value, const char* message) {
    ++checks;
    if (!value) { ++failures; std::printf("FAIL %s\n", message); }
}

enum class Fault {
    None, Prepare, Back, Prefill, SaveState, RestoreState, SaveTransfer, RestoreTransfer, Shape, Restored, RestoredBytes,
    History, Ineligible, CopyRefused, CopyError, Cells, RoundBegin, Solo, Batch, Kept, KeptState, Logits, PartialLogits,
    LogitBit, Probabilities, MissingProbabilities, ProbabilityBit, ProbabilityId, ProbabilityDuplicate, ProbabilityNan,
    ProbabilityInfinity, LogsumBit, LogsumInfinity, TopBit, TopOrder, PartialProbabilities, Pick, InvalidPick, LastPick,
    Nan, Infinity, AllNegativeInfinity, Masked, SignedZero, HeadOwner, RowOrder, PrivateTail, Group, Rewind
};

class Session;
struct Output {
    Session* session = nullptr;
    int row = 0;
    std::array<float, kVocab> logits{};
    int32_t pick = -1;
    bool logits_read = false, probabilities_read = false;
};
struct Engine {
    Fault fault = Fault::None;
    int fault_slot = 1;
    bool copy_support = true, limited_private_capacity = false, fallback_batch = false;
    int disabled_slot = -1, capacity = 64, row_cap = 64, verify_rows = 3;
    int operations = 0, native_rows = 0, batch_calls = 0, solo_calls = 0, committed_slots = 0, rounds = 0;
    bool batched = false;
    std::vector<Output> head;
    std::vector<Session*> pending;
    std::vector<std::vector<int>> groups;
    std::vector<std::vector<int>> windows;
    std::vector<std::pair<int64_t, int64_t>> copies;
};

uint64_t mix(uint64_t key, uint64_t token) { return (key ^ (token + 17)) * 1099511628211ull; }

class Session final : public ModelSession {
public:
    Session(Engine& engine, int slot) : engine_(engine), slot_(slot) {}
    bool fault(Fault what) const { return engine_.fault == what && (engine_.fault_slot < 0 || engine_.fault_slot == slot_); }
    bool output_fault(Fault what) const { return engine_.batched && fault(what); }
    Result failed(const char* message, Status status = Status::Error) const { return {status, message}; }
    Engine& engine() { return engine_; }
    int prefills = 0, ends = 0, full_reads = 0;
    int64_t position = 0;

    bool copies_cells() const override { return engine_.copy_support && slot_ != engine_.disabled_slot; }
    int batch_rows() const override { return engine_.row_cap; }
    int batch_capacity() const override { return engine_.capacity; }
    int max_verify_window() const override { return engine_.verify_rows; }
    Result prepare() override {
        ++engine_.operations;
        return fault(Fault::Prepare) ? failed("prepare") : Result{};
    }
    Result kv_back(int64_t positions) override {
        ++engine_.operations;
        if (engine_.limited_private_capacity && slot_ > 0 && positions > 32 && shared_prefix_ < kPrefix)
            return failed("private prefix does not fit", Status::Refused);
        return fault(Fault::Back) ? failed("back", Status::Refused) : Result{};
    }
    Result prefill_chunk(const PrefillRequest& r) override {
        ++engine_.operations;
        ++prefills;
        full_reads += r.n_tokens == kPrefix;
        if (fault(Fault::Prefill)) return failed("prefill");
        if (!engine_.pending.empty() || r.pos != 0 || r.rows_after != 0 || r.n_tokens < 1)
            return failed("prompt before commit or at wrong boundary");
        cells_.assign(r.tokens, r.tokens + r.n_tokens);
        history_ = cells_;
        position = r.n_tokens;
        shared_prefix_ = 0;
        state_ = 11;
        for (const int32_t token : cells_) state_ = mix(state_, (uint64_t) token);
        engine_.head.clear();
        return {};
    }
    void end_prompt() override { ++ends; }
    Result set_history(const int32_t* tokens, int64_t n) override {
        ++engine_.operations;
        if (fault(Fault::History)) return failed("history");
        if (n != position || pending_) return failed("history before running restore");
        history_.assign(tokens, tokens + n);
        return {};
    }
    bool can_copy_cells_from(const ModelSession& from, int64_t pos) const override {
        const auto* source = dynamic_cast<const Session*>(&from);
        return !fault(Fault::Ineligible) && source && source != this && &source->engine_ == &engine_ &&
               copies_cells() && !source->pending_ && pos >= 0 && pos <= source->position;
    }
    Result copy_cells_from(ModelSession& from, int64_t pos) override {
        ++engine_.operations;
        if (fault(Fault::CopyRefused)) return failed("copy refused", Status::Refused);
        if (fault(Fault::CopyError)) return failed("copy error");
        if (!can_copy_cells_from(from, pos)) return failed("copy ineligible");
        const auto& source = static_cast<const Session&>(from);
        if (!engine_.pending.empty()) return failed("copy before source commit");
        engine_.copies.emplace_back(source.position, pos);
        cells_.assign(source.cells_.begin(), source.cells_.begin() + pos);
        shared_prefix_ = pos;
        if (fault(Fault::Cells)) cells_[0] ^= 1;
        engine_.head.clear();
        return {};
    }
    Result running_state(int64_t pos, bool saving, core::RunningState& state) override {
        ++engine_.operations;
        if (fault(saving ? Fault::SaveState : Fault::RestoreState)) return failed("running state");
        if (!engine_.pending.empty() || pending_ || (saving && pos != position)) return failed("checkpoint before commit");
        state.head.resize(sizeof position + (fault(Fault::Shape) && !saving ? 1 : 0));
        if (saving) std::memcpy(state.head.data(), &position, sizeof position);
        state.regions = {{&state_, sizeof state_}};
        state.stream = this;
        engine_.head.clear();
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        ++engine_.operations;
        if (fault(Fault::Restored)) return failed("running restored");
        std::memcpy(&position, head, sizeof position);
        if (position != pos) return failed("wrong checkpoint position");
        if (fault(Fault::RestoredBytes)) state_ ^= 1;
        return {};
    }
    Result round_begin(int n) override {
        ++engine_.rounds;
        if (n < 1 || !engine_.pending.empty()) return failed("round before previous commit");
        return fault(Fault::RoundBegin) ? failed("round begin") : Result{};
    }
    Result decode_window(const DecodeRequest& request) override {
        ++engine_.solo_calls;
        engine_.batched = false;
        if (fault(Fault::Solo)) return failed("solo decode");
        if (!engine_.pending.empty()) return failed("solo before previous commit");
        engine_.head.clear();
        return execute(request);
    }
    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* requests, int n) override {
        if (engine_.fallback_batch) return ModelSession::decode_batch(sessions, requests, n);
        ++engine_.batch_calls;
        engine_.batched = true;
        if (!engine_.pending.empty() || n < 2) return failed("batch before previous commit");
        engine_.head.clear();
        std::vector<int> group, window;
        int rows = 0;
        for (int i = 0; i < n; ++i) {
            auto& session = *static_cast<Session*>(sessions[i]);
            if (&session.engine_ != &engine_ || session.fault(Fault::Batch)) return failed("batch decode");
            group.push_back(session.slot_);
            window.push_back(requests[i].n_tokens);
            rows += requests[i].n_tokens;
        }
        if (rows > engine_.capacity) return failed("batch capacity exceeded");
        engine_.groups.push_back(group);
        engine_.windows.push_back(window);
        for (int i = 0; i < n; ++i) {
            auto& session = *static_cast<Session*>(sessions[i]);
            if (session.output_fault(Fault::PrivateTail) && requests[i].pos > kPrefix && n > 1) {
                const auto& other = *static_cast<Session*>(sessions[(i + 1) % n]);
                if ((int64_t) session.cells_.size() > kPrefix && (int64_t) other.cells_.size() > kPrefix)
                    session.cells_[(size_t) kPrefix] = other.cells_[(size_t) kPrefix];
            }
            if (Result r = session.execute(requests[i]); !r.ok()) return r;
        }
        return {};
    }
    Result copy_logits(int row, float* out) override {
        if (output_fault(Fault::Logits)) return failed("copy logits");
        Output* record = find_row(row);
        if (!record || (output_fault(Fault::HeadOwner) && engine_.pending.back() != this)) return failed("overwritten head logits");
        const int count = output_fault(Fault::PartialLogits) ? kVocab - 1 : kVocab;
        const Output* copied = output_fault(Fault::RowOrder) && pending_tokens_.size() > 1
            ? find_row((row + 1) % (int) pending_tokens_.size()) : record;
        std::copy_n(copied->logits.data(), count, out);
        record->logits_read = true;
        return {};
    }
    Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override {
        Output* record = find_row(row);
        if (!record || !record->logits_read || n != 1 || top < 1 || top > 5) return failed("overwritten head probabilities");
        record->probabilities_read = true;
        if (output_fault(Fault::Probabilities)) return failed("native probabilities");
        if (output_fault(Fault::MissingProbabilities)) return failed("no native probabilities", Status::NotImplemented);
        ++engine_.native_rows;
        auto logits = record->logits;
        for (float& value : logits)
            if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) value = 0;
        if (!std::isfinite(*std::max_element(logits.begin(), logits.end()))) logits[0] = 0;
        const float high = *std::max_element(logits.begin(), logits.end());
        double sum = 0;
        for (const float value : logits) sum += std::exp((double) value - high);
        const float denominator = (float) (high + std::log(sum));
        out[0] = logits[(size_t) picks[0]] - denominator;
        out[1] = denominator;
        std::array<int32_t, kVocab> ids{};
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return logits[(size_t) a] > logits[(size_t) b]; });
        for (int j = 0; j < top; ++j) {
            std::memcpy(out + 2 + 2 * j, ids.data() + j, sizeof(int32_t));
            out[3 + 2 * j] = logits[(size_t) ids[(size_t) j]] - denominator;
        }
        if (output_fault(Fault::ProbabilityBit)) out[0] = std::nextafter(out[0], 0.f);
        if (output_fault(Fault::ProbabilityId)) { const int32_t id = kVocab; std::memcpy(out + 2, &id, sizeof id); }
        if (output_fault(Fault::ProbabilityDuplicate)) std::memcpy(out + 4, out + 2, sizeof(int32_t));
        if (output_fault(Fault::ProbabilityNan)) out[0] = std::numeric_limits<float>::quiet_NaN();
        if (output_fault(Fault::ProbabilityInfinity)) out[0] = std::numeric_limits<float>::infinity();
        if (output_fault(Fault::LogsumBit)) out[1] = std::nextafter(out[1], 100.f);
        if (output_fault(Fault::LogsumInfinity)) out[1] = -std::numeric_limits<float>::infinity();
        if (output_fault(Fault::TopBit)) out[3] = std::nextafter(out[3], 0.f);
        if (output_fault(Fault::TopOrder)) { std::swap(out[2], out[4]); std::swap(out[3], out[5]); }
        if (output_fault(Fault::PartialProbabilities)) out[2 + 2 * top - 1] = std::numeric_limits<float>::quiet_NaN();
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        if (n != (int) engine_.pending.size()) return failed("kept sessions differ from the last window");
        for (const Output& row : engine_.head)
            if (!row.logits_read || !row.probabilities_read) return failed("outputs not consumed before commit");
        for (int i = 0; i < n; ++i) {
            auto& session = *static_cast<Session*>(sessions[i]);
            if (session.fault(Fault::Kept)) return failed("kept");
            if (&session != engine_.pending[(size_t) i] || !session.pending_ || kept[i] < 1 || kept[i] > (int) session.pending_tokens_.size())
                return failed("wrong commit composition");
            session.state_ = session.pending_state_[(size_t) kept[i] - 1];
            if (session.output_fault(Fault::KeptState) && kept[i] < (int) session.pending_state_.size())
                session.state_ = session.pending_state_.back();
            session.history_.insert(session.history_.end(), session.pending_tokens_.begin(), session.pending_tokens_.begin() + kept[i]);
            session.position += kept[i];
            session.pending_ = false;
            ++engine_.committed_slots;
        }
        engine_.head.clear();
        engine_.pending.clear();
        return {};
    }

private:
    Result execute(const DecodeRequest& request) {
        ++engine_.operations;
        if (request.pos != position || request.n_tokens < 1 || request.n_tokens > engine_.verify_rows || pending_ ||
            (int64_t) history_.size() != position || (int64_t) cells_.size() < position || !request.row_tokens || !request.next_token)
            return failed("decode before commit, history restore or at invalid extent");
        pending_tokens_.assign(request.tokens, request.tokens + request.n_tokens);
        pending_state_.clear();
        cells_.resize((size_t) position + pending_tokens_.size());
        uint64_t current = state_;
        for (int row = 0; row < request.n_tokens; ++row) {
            const int64_t pos = position + row;
            const int32_t token = request.tokens[row];
            current = mix(current, (uint64_t) token);
            uint64_t key = current;
            for (int64_t p = 0; p < pos; ++p) key = mix(key, (uint64_t) cells_[(size_t) p]);
            for (const int32_t old : history_) key = mix(key, (uint64_t) old);
            for (int p = 0; p < row; ++p) key = mix(key, (uint64_t) request.tokens[p]);
            cells_[(size_t) pos] = token;
            pending_state_.push_back(current);
            Output out;
            out.session = this;
            out.row = row;
            for (int v = 0; v < kVocab; ++v) out.logits[(size_t) v] = (float) (((key >> (v % 13)) ^ (uint64_t) (v * 17)) % 4096) / 256;
            if (output_fault(Fault::LogitBit)) out.logits[0] = std::nextafter(out.logits[0], 100.f);
            if (output_fault(Fault::Nan)) out.logits[0] = std::numeric_limits<float>::quiet_NaN();
            if (output_fault(Fault::Infinity)) out.logits[0] = std::numeric_limits<float>::infinity();
            if (output_fault(Fault::AllNegativeInfinity)) out.logits.fill(-std::numeric_limits<float>::infinity());
            if (engine_.fault == Fault::Masked) out.logits[0] = -std::numeric_limits<float>::infinity();
            if (engine_.fault == Fault::SignedZero) out.logits[0] = output_fault(Fault::SignedZero) ? -0.f : 0.f;
            if (output_fault(Fault::Group) && engine_.groups.back() != engine_.groups.front()) out.logits[0] += 0.5f;
            if (output_fault(Fault::Rewind) && request.pos < last_batch_pos_) out.logits[0] += 0.5f;
            out.pick = (int32_t) (std::max_element(out.logits.begin(), out.logits.end()) - out.logits.begin());
            if (output_fault(Fault::Pick)) out.pick = (out.pick + 1) % kVocab;
            if (output_fault(Fault::InvalidPick)) out.pick = kVocab;
            request.row_tokens[row] = out.pick;
            engine_.head.push_back(out);
        }
        *request.next_token = request.row_tokens[request.n_tokens - 1];
        if (output_fault(Fault::LastPick)) *request.next_token = (*request.next_token + 1) % kVocab;
        if (engine_.batched) last_batch_pos_ = request.pos;
        pending_ = true;
        engine_.pending.push_back(this);
        return {};
    }
    Output* find_row(int row) {
        for (Output& out : engine_.head)
            if (out.session == this && out.row == row && pending_) return &out;
        return nullptr;
    }
    Engine& engine_;
    int slot_;
    uint64_t state_ = 11;
    int64_t shared_prefix_ = 0, last_batch_pos_ = -1;
    std::vector<int32_t> cells_, history_, pending_tokens_;
    std::vector<uint64_t> pending_state_;
    bool pending_ = false;
};

bool save(const core::RunningState& state, uint8_t* bytes, std::string& error) {
    const auto& session = *static_cast<Session*>(state.stream);
    if (session.fault(Fault::SaveTransfer)) { error = "save transfer"; return false; }
    bytes += state.head.size();
    for (const auto& region : state.regions) { std::memcpy(bytes, region.dev, region.bytes); bytes += region.bytes; }
    return true;
}

bool restore(const core::RunningState& state, const uint8_t* bytes, std::string& error) {
    const auto& session = *static_cast<Session*>(state.stream);
    if (session.fault(Fault::RestoreTransfer)) { error = "restore transfer"; return false; }
    bytes += state.head.size();
    for (const auto& region : state.regions) { std::memcpy(region.dev, bytes, region.bytes); bytes += region.bytes; }
    return true;
}

struct Fixture {
    Engine engine;
    std::vector<std::unique_ptr<Session>> owners;
    std::vector<ModelSession*> sessions;
    std::vector<int32_t> prompt;
    SessionSharedBatchCheck output;
    SessionCheckTransfers transfers{save, restore};
    explicit Fixture(int n = 6) {
        for (int i = 0; i < n; ++i) {
            owners.push_back(std::make_unique<Session>(engine, i));
            sessions.push_back(owners.back().get());
        }
        for (int i = 0; i <= kPrefix; ++i) prompt.push_back((i * 7 + 3) % kVocab);
    }
    Result run(int steps = 4) {
        return check_session_shared_batch(sessions.data(), (int) sessions.size(), prompt, steps, kVocab, transfers, output);
    }
};

void successful() {
    Fixture f;
    const Result result = f.run();
    check(result.ok(), result.message.c_str());
    check(f.output.supported && f.output.windows == 18 && f.output.copies == 20 && f.output.rows > 72 && f.output.max_logprob_delta == 0,
          "full groups, reversed groups and pairs preserve exact native output bits");
    check(f.output.windows == f.engine.batch_calls && f.engine.native_rows == 2 * f.output.rows,
          "every solo and batch row copies its native probabilities");
    check(f.engine.solo_calls == 72 && f.engine.committed_slots == 144,
          "all references run on the original source and all sessions commit every phase");
    check(f.engine.pending.empty(), "the completed diagnostic leaves no pending output or commit");
    check(f.owners[0]->prefills == 1 && f.owners[0]->full_reads == 1 && f.owners[0]->ends == 1,
          "the original source reads its prefix exactly once");
    for (size_t i = 1; i < f.owners.size(); ++i)
        check(f.owners[i]->full_reads == 0 && f.owners[i]->prefills == 4 && f.owners[i]->ends == 4,
              "destinations reset with a private sentinel before each copy");
    for (const auto& copy : f.engine.copies)
        check(copy.first > kPrefix && copy.second == kPrefix, "all copies use an earlier prefix of an advanced source");
    check(f.engine.groups.front() == std::vector<int>({0, 1, 2, 3, 4, 5}) &&
          f.engine.groups[3] == std::vector<int>({0, 5, 4, 3, 2, 1}) && f.engine.groups[6] == std::vector<int>({2, 3}),
          "slot order and pair composition change while backing addresses survive");
    check(f.engine.windows.front() == std::vector<int>({1, 2, 3, 1, 2, 3}), "private tails have unequal lengths");
    check(f.output.summary().find("max |d_logprob|=0: PASSED") != std::string::npos &&
          f.output.report.find("shared batch round 2 slots 2 3") != std::string::npos,
          "the summary distinguishes actual batch windows and exact native parity");
}

void capacities() {
    for (const int n : {2, 3, 6, 8, 16, 24, 32}) {
        for (const int capacity : {2, 3, 4, 6, 8, 16, 64}) {
            Fixture f(n);
            f.engine.capacity = capacity;
            f.engine.verify_rows = 1 + (n + capacity) % 3;
            f.engine.limited_private_capacity = true;
            const Result result = f.run();
            check(result.ok(), result.message.c_str());
            check(f.output.supported && f.output.max_logprob_delta == 0 && f.engine.native_rows == 2 * f.output.rows,
                  "supported concurrency and window capacities preserve all native rows");
            std::vector<bool> seen((size_t) n);
            for (size_t i = 0; i < f.engine.groups.size(); ++i) {
                const auto& group = f.engine.groups[i];
                const auto& window = f.engine.windows[i];
                check(group.size() >= 2 && std::accumulate(window.begin(), window.end(), 0) <= capacity,
                      "every planned group batches at least two slots within its row capacity");
                for (const int slot : group) seen[(size_t) slot] = true;
            }
            check(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }), "every session participates at bounded capacity");
        }
    }
    Fixture f;
    f.engine.limited_private_capacity = true;
    check(f.sessions[1]->kv_back(kPrefix + 7).status == Status::Refused, "a private full prefix does not fit before sharing");
    check(f.run().ok(), "native shared batches fit by backing destination tails after the physical prefix copy");
}

void faults() {
    for (const Fault fault : {Fault::Prepare, Fault::Back, Fault::Prefill, Fault::SaveState, Fault::RestoreState, Fault::SaveTransfer,
                             Fault::RestoreTransfer, Fault::Shape, Fault::Restored, Fault::RestoredBytes, Fault::History,
                             Fault::Ineligible, Fault::CopyRefused, Fault::CopyError, Fault::Cells, Fault::RoundBegin, Fault::Solo,
                             Fault::Batch, Fault::Kept, Fault::KeptState, Fault::Logits, Fault::PartialLogits, Fault::LogitBit,
                             Fault::Probabilities, Fault::MissingProbabilities, Fault::ProbabilityBit, Fault::ProbabilityId,
                             Fault::ProbabilityDuplicate, Fault::ProbabilityNan, Fault::ProbabilityInfinity, Fault::LogsumBit,
                             Fault::LogsumInfinity, Fault::TopBit, Fault::TopOrder, Fault::PartialProbabilities, Fault::Pick,
                             Fault::InvalidPick, Fault::LastPick, Fault::Nan, Fault::Infinity, Fault::AllNegativeInfinity,
                             Fault::SignedZero, Fault::HeadOwner, Fault::RowOrder, Fault::PrivateTail, Fault::Group, Fault::Rewind}) {
        Fixture f;
        f.engine.fault = fault;
        if (fault == Fault::SaveState || fault == Fault::SaveTransfer || fault == Fault::Solo || fault == Fault::RoundBegin)
            f.engine.fault_slot = 0;
        const Result result = f.run();
        const std::string label = "operation and native parity failure is detected: " + std::to_string((int) fault);
        check(!result.ok() && !result.message.empty(), label.c_str());
        if (fault == Fault::Back || fault == Fault::Ineligible || fault == Fault::CopyRefused)
            check(result.status == Status::Refused, "resource refusal retains its status");
        if (fault == Fault::Prefill) check(f.owners[1]->ends == 1, "failed dirty prompt reads release the prompt workspace");
        if (fault == Fault::ProbabilityBit || fault == Fault::LogsumBit || fault == Fault::TopBit)
            check(f.output.max_logprob_delta > 0, "one native probability bit is measured before rejection");
        if (fault == Fault::Group || fault == Fault::Rewind)
            check(f.output.windows >= 3, "a stale composition or rewind is detected after the first group passed");
        if (fault == Fault::PrivateTail || fault == Fault::KeptState)
            check(f.output.windows >= 1, "private-tail contamination or rejected state is detected in a later window");
    }
    Fixture f;
    f.engine.fault = Fault::Masked;
    check(f.run().ok(), "identical masked negative-infinity logits remain valid");
    Fixture serial;
    serial.engine.fallback_batch = true;
    check(!serial.run().ok(), "a sequential fallback cannot masquerade as a native shared-head batch");
}

void validation() {
    for (int unsupported = 0; unsupported < 6; ++unsupported) {
        Fixture f;
        if (unsupported == 0) f.engine.copy_support = false;
        if (unsupported == 1) f.engine.disabled_slot = 3;
        if (unsupported == 2) f.engine.row_cap = 0;
        if (unsupported == 3) f.engine.row_cap = 1;
        if (unsupported == 4) f.engine.capacity = 1;
        if (unsupported == 5) f.engine.verify_rows = 0;
        check(f.run().ok() && !f.output.supported && f.engine.operations == 0 && !f.output.unsupported.empty() &&
              f.output.summary().find("not run") != std::string::npos, "unsupported native modes report their reason without mutation");
    }
    for (int invalid = 0; invalid < 9; ++invalid) {
        Fixture f;
        if (invalid == 0) f.sessions[1] = f.sessions[0];
        if (invalid == 1) f.sessions[1] = nullptr;
        if (invalid == 2) f.prompt.clear();
        if (invalid == 3) f.prompt.resize(1);
        if (invalid == 4) f.prompt[0] = -1;
        if (invalid == 5) f.prompt[0] = kVocab;
        if (invalid == 6) f.transfers.save = nullptr;
        if (invalid == 7) f.transfers.restore = nullptr;
        if (invalid == 8) f.sessions.resize(1);
        check(!f.run().ok() && f.engine.operations == 0, "malformed shared-batch input fails before session mutation");
    }
    Fixture f;
    check(!check_session_shared_batch(nullptr, 2, f.prompt, 4, kVocab, f.transfers, f.output).ok(), "null session array is rejected");
    check(!f.run(0).ok(), "zero rounds are rejected");
    check(!check_session_shared_batch(f.sessions.data(), 6, f.prompt, 4, 0, f.transfers, f.output).ok(), "empty vocabulary is rejected");
    check(!check_session_shared_batch(f.sessions.data(), 6, f.prompt, 4, (int64_t) INT32_MAX + 1, f.transfers, f.output).ok(),
          "unrepresentable vocabulary is rejected");
}

void captured_rows() {
    struct Capture {
        int64_t solo = 0, batch = 0;
        int fail_on = -1;
    } captured;
    const SessionCheckRows sink{&captured, [](void* context, const SessionCheckRow& row) -> Result {
        auto& count = *static_cast<Capture*>(context);
        check(row.round >= 0 && row.round < 4 && row.phase >= 0 && row.phase < 3 && row.slot >= 0 && row.slot < 6 &&
              row.row >= 0 && row.row < 3 && row.pos >= kPrefix && row.vocab == kVocab && row.input >= 0 && row.input < kVocab &&
              row.pick >= 0 && row.pick < kVocab && row.logits && row.probabilities && row.probability_fields == 12,
              "every captured native row identifies its complete diagnostic context");
        if ((int) row.batched == count.fail_on) return {Status::Error, "row capture refused"};
        (row.batched ? count.batch : count.solo)++;
        return {};
    }};
    Fixture f;
    check(check_session_shared_batch(f.sessions.data(), 6, f.prompt, 4, kVocab, f.transfers, f.output, sink).ok(),
          "the shared native diagnostic captures complete rows before each head changes");
    check(captured.solo == f.output.rows && captured.batch == f.output.rows,
          "both original-source references and actual batch rows reach the capture sink");
    for (const int failed_phase : {0, 1}) {
        Fixture failed;
        captured = {};
        captured.fail_on = failed_phase;
        const Result result = check_session_shared_batch(failed.sessions.data(), 6, failed.prompt, 4, kVocab,
                                                         failed.transfers, failed.output, sink);
        check(!result.ok() && result.message == "row capture refused", "reference and batch capture failures cannot pass silently");
    }
}
}  // namespace

int main() {
    successful();
    capacities();
    faults();
    validation();
    captured_rows();
    std::printf("session_shared_batch_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
