// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/tokenizer/added_tokens.h"

#include <algorithm>
#include <cstring>
#include <utility>

namespace flyx {

AddedTokens::AddedTokens(std::vector<Token> tokens) : tokens_(std::move(tokens)) {
  const auto first = [](const Token& t) { return t.content.empty() ? 256 : int(uint8_t(t.content[0])); };
  std::stable_sort(tokens_.begin(), tokens_.end(), [&](const Token& a, const Token& b) {
    return first(a) != first(b) ? first(a) < first(b) : a.content.size() > b.content.size();
  });
  for (const Token& t : tokens_) {
    if (t.content.empty()) break;
    const uint8_t b0 = uint8_t(t.content[0]);
    ++first_[b0 + 1];
    if (t.content.size() == 1) {
      alone_[b0] = true;
    } else {
      const uint8_t b1 = uint8_t(t.content[1]);
      second_[b0][b1 >> 6] |= uint64_t(1) << (b1 & 63);
    }
  }
  for (size_t b = 0; b < 256; ++b)
    if (first_[b + 1] > 0) only_first_ = only_first_ == -1 ? int(b) : -2;
  for (size_t b = 0; b < 256; ++b) first_[b + 1] += first_[b];
}

const AddedTokens::Token* AddedTokens::next(std::string_view text, size_t* at, TemplateSpans& written) const {
  const auto* const p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = first_[256] > 0 ? text.size() : 0;  // (no tokens: none anywhere)
  for (size_t i = *at; i < n; ++i) {
    if (only_first_ >= 0) {
      const void* found = std::memchr(p + i, only_first_, n - i);
      if (!found) break;
      i = size_t(static_cast<const uint8_t*>(found) - p);
    } else {
      while (i < n && first_[p[i]] == first_[p[i] + 1]) ++i;
      if (i == n) break;
    }
    const uint8_t b0 = p[i];
    if (!alone_[b0] && (i + 1 == n || !((second_[b0][p[i + 1] >> 6] >> (p[i + 1] & 63)) & 1))) continue;
    for (uint32_t k = first_[b0]; k < first_[b0 + 1]; ++k) {
      const Token& t = tokens_[k];
      if (text.compare(i, t.content.size(), t.content) != 0) continue;
      if (t.special && !written.hold(i, i + t.content.size())) continue;
      *at = i;
      return &t;
    }
  }
  *at = text.size();
  return nullptr;
}

int32_t AddedTokens::id_of(std::string_view content) const {
  for (const Token& t : tokens_)
    if (t.content == content) return t.id;
  return -1;
}

}  // namespace flyx
