// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Per-token log-probabilities and teacher-forcing continuation scoring types and helpers.
#pragma once

#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

#include "core/tokenizer/tokenizer.h"
#include "flyx/backend_types.h"

namespace flyx {

struct TokenLogprobEntry {
  int32_t token_id = -1;
  flyx_token_logprob lp{};
};

// Aligns streamed raw token logprobs against OutputParser's split reasoning/content slices so structural tags
// (<think>, </think>, tool call wrappers) and reasoning tokens are omitted from content logprobs without drift.
class ContentLogprobAligner {
 public:
  void feed(const Tokenizer& tok, std::string_view text, const int32_t* toks, const flyx_token_logprob* lps, int n);
  // Matches a reasoning (collect=false) or content (collect=true) text slice against the raw stream.
  std::vector<TokenLogprobEntry> match_slice(std::string_view text, bool collect);
  // Advances past non-content output (e.g., tool calls) so subsequent content cannot falsely match inside it.
  void skip_to_end();
  // Advances past non-content output up to a trailing slice emitted in the same parser batch.
  void skip_before_tail(std::string_view tail);

 private:
  struct Span {
    size_t begin = 0;
    size_t end = 0;
    TokenLogprobEntry entry;
  };
  std::string raw_;
  size_t raw_base_ = 0;
  size_t raw_cur_ = 0;
  std::deque<Span> spans_;
};

inline constexpr size_t kMaxScoreContinuations = 1024;
inline constexpr size_t kMaxScoreTotalTokens = 131072;

struct ScoreSpec {
  // One or more token continuations to score against the same prompt (at least one, each non-empty).
  std::vector<std::vector<int32_t>> continuations;
  int top_logprobs = 0;       // 0..FLYX_MAX_TOP_LOGPROBS
  bool no_prefix_reuse = false;
};

struct ScoreContinuationResult {
  std::vector<TokenLogprobEntry> tokens;
  double sum_logprob = 0.0;
  double mean_logprob = 0.0;
};

struct ScoreResult {
  int prompt_tokens = 0;
  int cached_tokens = 0;
  int scored_tokens = 0;
  std::vector<ScoreContinuationResult> results;
};

// Validate a ScoreSpec against vocab size, prompt length, and max_ctx.
bool validate_score_spec(const ScoreSpec& spec, int32_t vocab, int32_t prompt_len, int32_t max_ctx, std::string* err);

// Tokenize a UTF-8 continuation string after a prompt without double-BOS.
// When prompt_text and prompt_tokens are non-empty, encodes (prompt_text + continuation) while preserving
// prompt_literal on the prompt prefix; if the resulting token sequence starts with prompt_tokens, returns the
// trailing suffix (matching full-sequence tokenization). Otherwise (cross-boundary BPE merge or explicit
// prompt_tokens without prompt_text), encodes continuation directly via tok.encode() without prepending BOS.
std::vector<int32_t> tokenize_continuation(const Tokenizer& tok, std::string_view prompt_text,
                                           const std::vector<int32_t>& prompt_tokens,
                                           const std::vector<TextSpan>* prompt_literal, std::string_view continuation);

}  // namespace flyx
