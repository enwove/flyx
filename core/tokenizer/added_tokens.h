// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The tokens a tokenizer finds in a text before it splits the rest: a chat template's marks, <think>, <tool_call>.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "core/interfaces/chat.h"

namespace flyx {

using interfaces::TextSpan;

// The spans of a text the chat template wrote (sorted; null: all of it), asked about from left to right.
class TemplateSpans {
 public:
  explicit TemplateSpans(const std::vector<TextSpan>* spans) : spans_(spans) {}
  // Whether [begin, end) lies inside one of them; begin only grows from one call to the next.
  bool hold(size_t begin, size_t end) {
    if (!spans_) return true;
    while (at_ < spans_->size() && (*spans_)[at_].end <= begin) ++at_;
    return at_ < spans_->size() && (*spans_)[at_].begin <= begin && end <= (*spans_)[at_].end;
  }

 private:
  const std::vector<TextSpan>* spans_;
  size_t at_ = 0;
};

class AddedTokens {
 public:
  struct Token {
    std::string content;
    int32_t id;
    bool special;  // read only where the template wrote it
  };

  AddedTokens() = default;
  explicit AddedTokens(std::vector<Token> tokens);

  // The next token in the text from *at on, leftmost first and the longest of those that start there, and its place in
  // *at; null, and *at the text's end: none.
  const Token* next(std::string_view text, size_t* at, TemplateSpans& written) const;
  // The id of the token with this content; -1: none.
  int32_t id_of(std::string_view content) const;

 private:
  std::vector<Token> tokens_;  // by first byte, the longest first; those without content after all others
  // Per first byte: its tokens are tokens_[first_[b], first_[b + 1]); the second bytes they have (a 256-bit set), and
  // whether one is that byte alone.  A place neither allows is passed over without comparing (a harmony vocabulary's
  // ~1K "<|reserved_...|>" tokens at every '<' of a markup text).
  std::array<uint32_t, 257> first_{};
  std::array<std::array<uint64_t, 4>, 256> second_{};
  std::array<bool, 256> alone_{};
  int only_first_ = -1;  // the first byte of every token, where they share one: found by memchr
};

}  // namespace flyx
