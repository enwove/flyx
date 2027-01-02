// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Depth guard for untrusted JSON text before nlohmann::json parsing.
// nlohmann parses iteratively, but copying, dumping, and walking a parsed value
// recurse once per nesting level; rejecting deeper inputs bounds stack depth.
#pragma once

#include <cstddef>
#include <string_view>

#include "core/interfaces/byte_scan.h"

namespace flyx::interfaces {

inline constexpr size_t kMaxConfigBytes = 16u << 20;
inline constexpr int kMaxJsonDepth = 64;

// Whether no array or object in `s` is nested more than `max_depth` deep (brackets inside strings do not count).
inline bool json_depth_within(std::string_view s, int max_depth = kMaxJsonDepth) {
  int depth = 0;
  const char* p = s.data();
  const size_t n = s.size();
  size_t i = 0;
  while (i < n) {
    const char c = p[i++];
    if (c == '"') {
      while ((i = find_byte<AnyOf<'"', '\\'>>(p, i, n)) < n && p[i] == '\\') i += 2;
      if (i++ >= n) return true;
    } else if (c == '{' || c == '[') {
      if (++depth > max_depth) return false;
    } else if (c == '}' || c == ']') {
      if (depth > 0) --depth;
    }
  }
  return true;
}

}  // namespace flyx::interfaces
