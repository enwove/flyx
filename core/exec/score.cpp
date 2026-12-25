// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/score.h"

#include <algorithm>

#include "flyx/backend_abi.h"

namespace flyx {

bool validate_score_spec(const ScoreSpec& spec, int32_t vocab, int32_t prompt_len, int32_t max_ctx, std::string* err) {
  if (spec.top_logprobs < 0 || spec.top_logprobs > FLYX_MAX_TOP_LOGPROBS) {
    if (err) *err = "top_logprobs must be between 0 and " + std::to_string(FLYX_MAX_TOP_LOGPROBS);
    return false;
  }
  if (spec.continuations.empty()) {
    if (err) *err = "score requires at least one continuation";
    return false;
  }
  if (spec.continuations.size() > kMaxScoreContinuations) {
    if (err)
      *err = "score supports at most " + std::to_string(kMaxScoreContinuations) + " continuations per request";
    return false;
  }
  const int limit = max_ctx - FLYX_MAX_ROWS;
  size_t total_tokens = 0;
  for (size_t i = 0; i < spec.continuations.size(); ++i) {
    const auto& c = spec.continuations[i];
    if (c.empty()) {
      if (err) *err = "continuation " + std::to_string(i) + " is empty";
      return false;
    }
    if (c.size() > kMaxScoreTotalTokens - total_tokens) {
      if (err)
        *err = "total continuation tokens exceed maximum of " + std::to_string(kMaxScoreTotalTokens) + " per request";
      return false;
    }
    total_tokens += c.size();
    const int64_t total_prefill = int64_t(prompt_len) + int64_t(c.size()) - 1;
    if (total_prefill > limit) {
      if (err)
        *err = "prompt + continuation " + std::to_string(i) + " (" + std::to_string(total_prefill) +
               " prefill tokens) does not fit the context (at most " + std::to_string(std::max(0, limit)) +
               " in a context of " + std::to_string(max_ctx) + ")";
      return false;
    }
    for (int32_t t : c) {
      if (t < 0 || t >= vocab) {
        if (err)
          *err = "continuation token id " + std::to_string(t) + " is outside the vocabulary [0, " +
                 std::to_string(vocab) + ")";
        return false;
      }
    }
  }
  return true;
}

std::vector<int32_t> tokenize_continuation(const Tokenizer& tok, std::string_view prompt_text,
                                           const std::vector<int32_t>& prompt_tokens,
                                           const std::vector<TextSpan>* prompt_literal, std::string_view continuation) {
  if (continuation.empty()) return {};
  if (!prompt_text.empty() && !prompt_tokens.empty()) {
    std::string full;
    full.reserve(prompt_text.size() + continuation.size());
    full.append(prompt_text);
    full.append(continuation);
    std::vector<TextSpan> lit;
    const std::vector<TextSpan>* lit_ptr = nullptr;
    if (prompt_literal) {
      lit = *prompt_literal;
      lit.push_back({prompt_text.size(), full.size()});
      lit_ptr = &lit;
    }
    const std::vector<int32_t> full_ids = tok.encode(full, lit_ptr);
    if (full_ids.size() > prompt_tokens.size() &&
        std::equal(prompt_tokens.begin(), prompt_tokens.end(), full_ids.begin())) {
      return std::vector<int32_t>(full_ids.begin() + static_cast<std::ptrdiff_t>(prompt_tokens.size()), full_ids.end());
    }
  }
  // Standalone continuation encoding without prepending BOS/prefix().
  return tok.encode(continuation);
}

void ContentLogprobAligner::feed(const Tokenizer& tok, std::string_view text, const int32_t* toks,
                                 const flyx_token_logprob* lps, int n) {
  const size_t chunk_begin = raw_base_ + raw_.size();
  raw_.append(text);
  const size_t chunk_end = raw_base_ + raw_.size();
  if (!toks || !lps || n <= 0) return;

  size_t sum_bytes = 0;
  for (int i = 0; i < n; ++i) sum_bytes += tok.token_bytes(toks[i]).size();

  size_t cur = chunk_begin;
  for (int i = 0; i < n; ++i) {
    const size_t len = tok.token_bytes(toks[i]).size();
    size_t b = cur;
    size_t e = (sum_bytes == text.size()) ? (cur + len)
                                          : (i + 1 == n ? chunk_end : std::min(chunk_end, cur + len));
    if (e < b) e = b;
    spans_.push_back({b, e, TokenLogprobEntry{toks[i], lps[i]}});
    cur = e;
  }
}

std::vector<TokenLogprobEntry> ContentLogprobAligner::match_slice(std::string_view text, bool collect) {
  std::vector<TokenLogprobEntry> out;
  if (text.empty()) return out;
  const size_t search_from = raw_cur_ >= raw_base_ ? (raw_cur_ - raw_base_) : 0;
  const size_t pos = raw_.find(text, search_from);
  if (pos == std::string::npos) return out;

  const size_t at = raw_base_ + pos;
  const size_t end = at + text.size();
  raw_cur_ = end;

  // Drop tokens that ended completely before this slice (structural tags or prior skipped output).
  while (!spans_.empty() && spans_.front().end <= at) spans_.pop_front();

  if (collect) {
    while (!spans_.empty() && spans_.front().begin < end) {
      out.push_back(spans_.front().entry);
      spans_.pop_front();
    }
  } else {
    while (!spans_.empty() && spans_.front().end <= end) spans_.pop_front();
  }

  // Keep memory O(1) on long generations.
  if (raw_cur_ > raw_base_ + 4096) {
    const size_t drop = raw_cur_ - raw_base_;
    raw_.erase(0, drop);
    raw_base_ += drop;
  }
  return out;
}

void ContentLogprobAligner::skip_to_end() {
  raw_cur_ = raw_base_ + raw_.size();
  spans_.clear();
  if (raw_cur_ > raw_base_ + 4096) {
    raw_.clear();
    raw_base_ = raw_cur_;
  }
}

void ContentLogprobAligner::skip_before_tail(std::string_view tail) {
  if (tail.empty()) {
    skip_to_end();
    return;
  }
  const size_t search_from = raw_cur_ >= raw_base_ ? (raw_cur_ - raw_base_) : 0;
  const size_t pos = raw_.rfind(tail);
  if (pos == std::string::npos || pos < search_from) {
    skip_to_end();
    return;
  }
  const size_t at = raw_base_ + pos;
  raw_cur_ = at;
  while (!spans_.empty() && spans_.front().end <= at) spans_.pop_front();
  if (raw_cur_ > raw_base_ + 4096) {
    const size_t drop = raw_cur_ - raw_base_;
    raw_.erase(0, drop);
    raw_base_ += drop;
  }
}

}  // namespace flyx
