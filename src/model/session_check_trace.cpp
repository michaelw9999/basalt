#include "basalt/model/session_check_trace.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>

namespace basalt::model {
namespace {
constexpr std::array<uint8_t, 8> kMagic{{'B', 'S', 'B', 'T', 'R', 'C', '1', 0}};
constexpr std::array<uint32_t, 4> kAbi{{1, 0x01020304u, sizeof(float), sizeof(int64_t)}};
using Metadata = std::array<uint64_t, 12>;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
}  // namespace

SessionCheckTrace::~SessionCheckTrace() { close(); }

void SessionCheckTrace::close() {
    if (reference_) { std::fclose(reference_); reference_ = nullptr; }
    if (output_) { std::fclose(output_); output_ = nullptr; }
}

Result SessionCheckTrace::fail(const std::string& error) {
    if (failure_.ok()) failure_ = {Status::Error, "shared batch trace: " + error};
    return failure_;
}

Result SessionCheckTrace::open(const std::string& output, const std::string& reference) {
    if (opened_) return fail("already opened");
    opened_ = true;
    if (output.empty() && reference.empty()) return {};
    std::string out_path, ref_path;
    if (!output.empty() && !platform::absolute_path(output, out_path)) return fail("invalid output path");
    if (!reference.empty() && !platform::absolute_path(reference, ref_path)) return fail("invalid reference path");
    if (!out_path.empty() && out_path == ref_path) return fail("output and reference paths are the same");
    active_ = true;
    compared_ = !reference.empty();
    if (!reference.empty()) {
        reference_ = platform::open_file_utf8(reference, "rb");
        if (!reference_) return fail(reference + ": cannot read");
        std::array<uint8_t, kMagic.size()> magic{};
        std::array<uint32_t, kAbi.size()> abi{};
        if (std::fread(magic.data(), 1, sizeof magic, reference_) != sizeof magic || magic != kMagic ||
            std::fread(abi.data(), 1, sizeof abi, reference_) != sizeof abi || abi != kAbi)
            return fail("not a compatible native batch trace");
    }
    if (!output.empty()) {
        output_ = platform::open_file_utf8(output, "wb");
        if (!output_) return fail(output + ": cannot write");
        if (std::fwrite(kMagic.data(), 1, sizeof kMagic, output_) != sizeof kMagic ||
            std::fwrite(kAbi.data(), 1, sizeof kAbi, output_) != sizeof kAbi) return fail("header write failed");
    }
    return {};
}

SessionCheckRows SessionCheckTrace::rows() {
    if (!active_) return {};
    return {this, [](void* context, const SessionCheckRow& row) { return static_cast<SessionCheckTrace*>(context)->capture(row); }};
}

Result SessionCheckTrace::bytes(const void* data, size_t size, const char* what) {
    if (reference_) {
        std::array<uint8_t, 16384> buffer;
        const auto* expected = static_cast<const uint8_t*>(data);
        for (size_t at = 0; at < size;) {
            const size_t count = std::min(buffer.size(), size - at);
            if (std::fread(buffer.data(), 1, count, reference_) != count)
                return fail(std::string("truncated ") + what + " at record " + std::to_string(count_));
            if (std::memcmp(buffer.data(), expected + at, count) != 0) {
                size_t offset = 0;
                while (offset < count && buffer[offset] == expected[at + offset]) ++offset;
                return fail(std::string(what) + " differ at record " + std::to_string(count_) + " byte " + std::to_string(at + offset));
            }
            at += count;
        }
    }
    if (output_ && std::fwrite(data, 1, size, output_) != size) return fail(std::string(what) + " write failed");
    return {};
}

Result SessionCheckTrace::capture(const SessionCheckRow& row) {
    if (!failure_.ok()) return failure_;
    if (!opened_ || finished_ || !active_) return fail("row outside an active trace");
    if (count_ == UINT64_MAX || row.round < 0 || row.phase < 0 || row.phase > 2 || row.slot < 0 || row.row < 0 || row.pos < 0 ||
        row.vocab <= 0 || row.vocab > INT32_MAX || row.input < 0 || row.input >= row.vocab || row.pick < 0 || row.pick >= row.vocab ||
        !row.logits || !row.probabilities || row.probability_fields != 2 + 2 * std::min<int64_t>(5, row.vocab))
        return fail("invalid native row");
    const Metadata metadata{{1, count_, (uint64_t) row.batched, (uint64_t) row.round, (uint64_t) row.phase, (uint64_t) row.slot,
                              (uint64_t) row.row, (uint64_t) row.pos, (uint64_t) row.input, (uint64_t) row.pick,
                              (uint64_t) row.vocab, (uint64_t) row.probability_fields}};
    if (Result r = bytes(metadata.data(), sizeof metadata, "row metadata"); !r.ok()) return r;
    if (Result r = bytes(row.logits, (size_t) row.vocab * sizeof(float), "logits"); !r.ok()) return r;
    if (Result r = bytes(row.probabilities, (size_t) row.probability_fields * sizeof(float), "native probabilities"); !r.ok()) return r;
    ++count_;
    return {};
}

Result SessionCheckTrace::finish() {
    if (!opened_ || finished_) return fail("trace is not open");
    finished_ = true;
    if (failure_.ok() && active_) {
        if (count_ == 0) fail("no native rows were recorded");
        else {
            const Metadata footer{{2, count_}};
            if (Result r = bytes(footer.data(), sizeof footer, "footer"); !r.ok()) failure_ = r;
            if (failure_.ok() && reference_ && (std::fgetc(reference_) != EOF || std::ferror(reference_)))
                fail("extra data after the footer");
        }
    }
    if (output_) {
        if (std::fclose(output_) != 0) fail("output close failed");
        output_ = nullptr;
    }
    if (reference_) {
        if (std::fclose(reference_) != 0) fail("reference close failed");
        reference_ = nullptr;
    }
    return failure_;
}

std::string SessionCheckTrace::summary() const {
    if (!finished_ || !failure_.ok() || !active_ || count_ == 0) return {};
    return "shared batch native trace: " + std::to_string(count_) + (compared_ ? " rows compared; " : " rows recorded; ") +
           "full logits and native logprobs: " + (compared_ ? "BITWISE" : "COMPLETE");
}

}  // namespace basalt::model
