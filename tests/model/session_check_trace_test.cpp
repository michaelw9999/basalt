// Native batch traces compare complete buffers and reject every incomplete record.
#include "basalt/model/session_check_trace.hpp"
#include "basalt/platform/file.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {
using namespace basalt;
using namespace basalt::model;
int checks = 0, failures = 0;
void check(bool value, const char* message) {
    ++checks;
    if (!value) { ++failures; std::printf("FAIL %s\n", message); }
}

struct Sample {
    std::array<float, 16> logits{};
    std::array<float, 12> probabilities{};
    SessionCheckRow row;
    Sample() {
        for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) i / 8;
        probabilities[0] = 0;
        probabilities[1] = 2.5f;
        for (int i = 0; i < 5; ++i) {
            const int32_t id = 15 - i;
            std::memcpy(probabilities.data() + 2 + 2 * i, &id, sizeof id);
            probabilities[(size_t) 3 + 2 * i] = -0.25f * (float) i;
        }
        row = {2, 1, 3, 0, 97171, (int64_t) logits.size(), 7, 15, false, logits.data(), probabilities.data(), 12};
    }
};

struct Files {
    std::string base, reference, candidate, bad;
    Files() {
        base = platform::temp_dir() + "/basalt_native_batch_trace_" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "_" +
               std::to_string((uintptr_t) this);
        reference = base + ".reference";
        candidate = base + ".candidate";
        bad = base + ".bad";
    }
    ~Files() { platform::remove_file(reference); platform::remove_file(candidate); platform::remove_file(bad); }
};

Result produce(SessionCheckTrace& trace, int rows = 2) {
    Sample sample;
    const SessionCheckRows sink = trace.rows();
    if (!sink.capture) return {Status::Error, "missing trace callback"};
    for (int i = 0; i < rows; ++i) {
        sample.row.batched = i % 2 != 0;
        sample.row.row = i;
        sample.row.pos = 97171 + i;
        if (Result result = sink.capture(sink.context, sample.row); !result.ok()) return result;
    }
    return {};
}

std::vector<uint8_t> read(const std::string& path) {
    std::vector<uint8_t> result;
    std::FILE* file = platform::open_file_utf8(path, "rb");
    if (!file) return result;
    std::array<uint8_t, 4096> buffer{};
    for (size_t n; (n = std::fread(buffer.data(), 1, buffer.size(), file)) != 0;)
        result.insert(result.end(), buffer.begin(), buffer.begin() + (ptrdiff_t) n);
    std::fclose(file);
    return result;
}

bool write(const std::string& path, const std::vector<uint8_t>& data) {
    std::FILE* file = platform::open_file_utf8(path, "wb");
    if (!file) return false;
    const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), file) == data.size();
    return std::fclose(file) == 0 && ok;
}

bool compare(const std::string& path, std::string* error = nullptr) {
    SessionCheckTrace trace;
    Result result = trace.open({}, path);
    if (result.ok()) result = produce(trace);
    if (result.ok()) result = trace.finish();
    if (error) *error = result.message;
    if (!result.ok()) check(trace.summary().empty(), "a rejected trace cannot publish a success marker");
    return result.ok();
}

void roundtrip() {
    Files files;
    {
        SessionCheckTrace trace;
        check(trace.open(files.reference, {}).ok() && trace.enabled(), "an output path selects the shared native phase");
        check(trace.summary().empty(), "opening a trace is not completion evidence");
        check(produce(trace).ok() && trace.count() == 2, "record both original-source and actual-batch rows");
        check(trace.summary().empty(), "unfinalized rows cannot publish a success marker");
        check(trace.finish().ok(), "finalize a counted native trace");
        check(trace.summary() == "shared batch native trace: 2 rows recorded; full logits and native logprobs: COMPLETE",
              "the writer publishes an exact positive-count completion marker");
    }
    {
        SessionCheckTrace trace;
        check(trace.open(files.candidate, files.reference).ok() && trace.enabled(), "combined paths select the shared native phase");
        check(produce(trace).ok() && trace.finish().ok(), "compare every row and exact footer before success");
        check(trace.summary() == "shared batch native trace: 2 rows compared; full logits and native logprobs: BITWISE",
              "the reader publishes distinct full-buffer comparison evidence");
    }
    const auto good = read(files.reference);
    check(good == read(files.candidate), "independent identical traces match every byte");
    check(good.size() == 24 + 2 * (96 + 16 * sizeof(float) + 12 * sizeof(float)) + 96, "the format has no native struct padding");
    const std::array<uint8_t, 8> magic{{'B', 'S', 'B', 'T', 'R', 'C', '1', 0}};
    check(good.size() > magic.size() && std::memcmp(good.data(), magic.data(), magic.size()) == 0, "the trace has versioned batch-specific magic");
    check(compare(files.reference), "a completed native trace is accepted read-only");
    {
        SessionCheckTrace trace;
        check(trace.open({}, files.reference).ok() && trace.enabled() && trace.rows().capture && produce(trace).ok() && trace.finish().ok(),
              "a reference-only path selects and executes the native comparison");
    }
    for (size_t at = 0; at < good.size(); ++at) {
        auto changed = good;
        changed[at] ^= 1;
        check(write(files.bad, changed) && !compare(files.bad), "one changed bit anywhere in the complete trace is rejected");
    }
    for (size_t cut = 0; cut < good.size(); ++cut) {
        const std::vector<uint8_t> shortened(good.begin(), good.begin() + (ptrdiff_t) cut);
        check(write(files.bad, shortened) && !compare(files.bad), "truncation at every byte boundary is rejected");
    }
    for (const size_t at : {size_t{24 + 96 + 3}, size_t{24 + 96 + 16 * 4 + 3}}) {
        auto changed = good;
        changed[at] ^= 0x80;
        std::string error;
        check(write(files.bad, changed) && !compare(files.bad, &error) && error.find("differ") != std::string::npos,
              "signed zero differs in logits and native probabilities even when its numerical delta is zero");
    }
    auto extra = good;
    extra.push_back(0);
    check(write(files.bad, extra) && !compare(files.bad), "bytes after the counted footer are rejected");
    extra = good;
    extra.insert(extra.end() - 96, good.begin() + 24, good.end() - 96);
    check(write(files.bad, extra) && !compare(files.bad), "extra native rows before the footer are rejected");
    {
        SessionCheckTrace unfinished;
        check(unfinished.open(files.bad, {}).ok() && produce(unfinished).ok(), "write an unfinished native trace");
    }
    check(!compare(files.bad), "destructor cleanup cannot turn an unfinished trace into a completed result");
}

void chunked() {
    Files files;
    Sample sample;
    std::vector<float> logits(5001);
    for (size_t i = 0; i < logits.size(); ++i) logits[i] = (float) i / 256;
    sample.row.vocab = (int64_t) logits.size();
    sample.row.logits = logits.data();
    const auto run = [&](const std::string& output, const std::string& reference) {
        SessionCheckTrace trace;
        if (!trace.open(output, reference).ok()) return false;
        const auto sink = trace.rows();
        return sink.capture && sink.capture(sink.context, sample.row).ok() && trace.finish().ok();
    };
    check(run(files.reference, {}) && run(files.candidate, files.reference), "full vocabulary payloads span multiple bounded read chunks");
    logits[4096] = std::nextafter(logits[4096], 100.f);
    check(!run({}, files.reference), "a one-bit change beyond the first comparison chunk is detected");
}

void validation() {
    Files files;
    {
        SessionCheckTrace trace;
        check(trace.open({}, {}).ok() && !trace.enabled() && !trace.rows().capture && trace.finish().ok() && trace.summary().empty(),
              "ordinary diagnostics without paths do no trace work and report no trace claim");
    }
    {
        SessionCheckTrace trace;
        check(!trace.open({}, files.bad).ok(), "a missing reference fails before any rows");
    }
    {
        SessionCheckTrace trace;
        check(!trace.open(platform::temp_dir(), {}).ok(), "an unwritable output path is refused");
    }
    {
        SessionCheckTrace trace;
        check(trace.open(files.reference, {}).ok() && produce(trace).ok() && trace.finish().ok(), "prepare path collision reference");
    }
    const auto original = read(files.reference);
    {
        SessionCheckTrace trace;
        check(!trace.open(files.reference, files.reference).ok() && read(files.reference) == original,
              "an output cannot truncate the same reference path");
    }
    {
        SessionCheckTrace trace;
        check(trace.open(files.bad, {}).ok() && !trace.finish().ok() && trace.summary().empty(), "zero compared rows cannot pass");
    }
    {
        SessionCheckTrace trace;
        check(trace.open(files.bad, {}).ok() && !trace.open(files.candidate, {}).ok(), "trace handles cannot be reopened");
        check(!trace.finish().ok() && trace.summary().empty(), "an earlier error remains fatal at finalization");
    }
    {
        SessionCheckTrace trace;
        check(trace.open(files.bad, {}).ok() && produce(trace).ok(), "prepare row-after-footer rejection");
        const auto sink = trace.rows();
        check(trace.finish().ok(), "complete before invalid extra row");
        Sample sample;
        check(!sink.capture(sink.context, sample.row).ok() && trace.summary().empty(), "rows after finalization are rejected");
    }
    for (int invalid = 0; invalid < 13; ++invalid) {
        SessionCheckTrace trace;
        check(trace.open(files.bad, {}).ok(), "open validation trace");
        Sample sample;
        if (invalid == 0) sample.row.round = -1;
        if (invalid == 1) sample.row.phase = 3;
        if (invalid == 2) sample.row.slot = -1;
        if (invalid == 3) sample.row.row = -1;
        if (invalid == 4) sample.row.pos = -1;
        if (invalid == 5) sample.row.vocab = 0;
        if (invalid == 6) sample.row.vocab = (int64_t) INT32_MAX + 1;
        if (invalid == 7) sample.row.input = -1;
        if (invalid == 8) sample.row.pick = 16;
        if (invalid == 9) sample.row.logits = nullptr;
        if (invalid == 10) sample.row.probabilities = nullptr;
        if (invalid == 11) sample.row.probability_fields = 1;
        if (invalid == 12) sample.row.probability_fields = 13;
        const auto sink = trace.rows();
        check(!sink.capture(sink.context, sample.row).ok() && !trace.finish().ok() && trace.count() == 0,
              "invalid row extents and metadata are refused before reading buffers");
    }
}
}  // namespace

int main() {
    roundtrip();
    chunked();
    validation();
    std::printf("session_check_trace_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
