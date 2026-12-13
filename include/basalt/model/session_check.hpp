// Native continuation and positional-copy checks through the session interface.
#pragma once

#include "basalt/model/adapter.hpp"

namespace basalt::model {

/// Read each row's native outputs before another session can overwrite shared head buffers. A caller allowing a
/// missing native logprob hook still requires exact logits and compares the full vocabulary's double log-softmax.
/// On success, `next_token` receives the captured greedy token after the last compared row.
bool same_continuation(ModelSession& a, ModelSession& b, int32_t token, int64_t pos, int rows, int64_t vocab,
                       std::string& error, bool allow_logits_only = false, double* max_logprob_delta = nullptr,
                       int32_t* next_token = nullptr);

/// The existing running-state transfers; host tests provide synchronous transfers of their own state regions.
struct SessionCheckTransfers {
    bool (*save)(const core::RunningState&, uint8_t*, std::string&) = nullptr;
    bool (*restore)(const core::RunningState&, const uint8_t*, std::string&) = nullptr;
};

struct SessionCopyCheck {
    bool supported = false;
    int copies = 0;
    int64_t rows = 0;
    double max_logprob_delta = 0;
    std::string report;
    std::string summary() const;
};

/// One source reads the prompt. Each other session copies its current checkpoint, then copies it again after the
/// source has decoded beyond it. Both copies must restore the checkpoint exactly and continue with identical native
/// greedy picks, full logits and logprobs. An unsupported mode is reported explicitly without changing its sessions.
Result check_session_copy(ModelSession* const* sessions, int n, const std::vector<int32_t>& prompt, int steps,
                          int64_t vocab, const SessionCheckTransfers& transfers, SessionCopyCheck& out);

struct SessionSharedBatchCheck {
    bool supported = false;
    int64_t copies = 0;
    int64_t windows = 0;
    int64_t rows = 0;
    double max_logprob_delta = 0;
    std::string unsupported;
    std::string report;
    std::string summary() const;
};

/// A native row remains valid only during the callback. Both solo references and actual batch rows are delivered.
struct SessionCheckRow {
    int round = 0, phase = 0, slot = 0, row = 0;
    int64_t pos = 0, vocab = 0;
    int32_t input = -1, pick = -1;
    bool batched = false;
    const float* logits = nullptr;
    const float* probabilities = nullptr;
    int probability_fields = 0;
};

struct SessionCheckRows {
    void* context = nullptr;
    Result (*capture)(void*, const SessionCheckRow&) = nullptr;
};

/// Read one prefix, capture solo references on its original session, then compare actual batch windows after copying
/// that prefix to the other sessions. Distinct private tails, partial keeps, rewinds and changing slot compositions
/// must preserve every native output bit. Sessions without both positional copying and batching are reported explicitly.
Result check_session_shared_batch(ModelSession* const* sessions, int n, const std::vector<int32_t>& prompt, int steps,
                                  int64_t vocab, const SessionCheckTransfers& transfers, SessionSharedBatchCheck& out,
                                  const SessionCheckRows& rows = {});

}  // namespace basalt::model
