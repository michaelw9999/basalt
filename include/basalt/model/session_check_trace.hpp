#pragma once

#include "basalt/model/session_check.hpp"

#include <cstdio>

namespace basalt::model {

/// Streaming native rows for independently built batch diagnostics. A complete file ends with a counted footer;
/// comparisons require every metadata, logit and native probability byte, and reject unfinished or extra records.
class SessionCheckTrace {
public:
    SessionCheckTrace() = default;
    ~SessionCheckTrace();
    SessionCheckTrace(const SessionCheckTrace&) = delete;
    SessionCheckTrace& operator=(const SessionCheckTrace&) = delete;
    Result open(const std::string& output, const std::string& reference);
    SessionCheckRows rows();
    Result finish();
    bool enabled() const { return active_; }
    uint64_t count() const { return count_; }
    std::string summary() const;

private:
    Result capture(const SessionCheckRow& row);
    Result bytes(const void* data, size_t size, const char* what);
    Result fail(const std::string& error);
    void close();
    std::FILE* output_ = nullptr;
    std::FILE* reference_ = nullptr;
    uint64_t count_ = 0;
    bool opened_ = false, active_ = false, compared_ = false, finished_ = false;
    Result failure_;
};

}  // namespace basalt::model
