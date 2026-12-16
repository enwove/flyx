// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Depth guard for untrusted JSON text before nlohmann::json parsing.
// nlohmann parses iteratively, but copying, dumping, and walking a parsed value
// recurse once per nesting level; rejecting deeper inputs bounds stack depth.
#pragma once

#include <bit>
#include <cstdint>
#include <cstring>
#include <string_view>
#if defined(__SSE2__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace flyx::interfaces {

inline constexpr size_t kMaxConfigBytes = 16u << 20;
inline constexpr int kMaxJsonDepth = 64;

// Whether no array or object in `s` is nested more than `max_depth` deep (brackets inside strings do not count).
inline bool json_depth_within(std::string_view s, int max_depth = kMaxJsonDepth) {
  int depth = 0;
  const char* p = s.data();
  const size_t n = s.size();
  size_t i = 0;
#if defined(__SSE2__) || defined(_M_X64)
  const __m128i v_quote = _mm_set1_epi8('"');
  const __m128i v_slash = _mm_set1_epi8('\\');
#endif
  while (i < n) {
    const char c = p[i++];
    if (c == '"') {
      for (;;) {
#if defined(__SSE2__) || defined(_M_X64)
        while (i + 16 <= n) {
          const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
          const int mask = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi8(v, v_quote), _mm_cmpeq_epi8(v, v_slash)));
          if (mask) {
            i += size_t(std::countr_zero(unsigned(mask)));
            break;
          }
          i += 16;
        }
#else
        constexpr uint64_t kQuote = 0x2222222222222222ull;
        constexpr uint64_t kSlash = 0x5c5c5c5c5c5c5c5cull;
        constexpr uint64_t kLo = 0x0101010101010101ull;
        constexpr uint64_t kHi = 0x8080808080808080ull;
        while (i + 8 <= n) {
          uint64_t w;
          std::memcpy(&w, p + i, 8);
          const uint64_t q = w ^ kQuote;
          const uint64_t b = w ^ kSlash;
          if ((((q - kLo) & ~q & kHi) | ((b - kLo) & ~b & kHi)) != 0) break;
          i += 8;
        }
#endif
        while (i < n && p[i] != '"' && p[i] != '\\') ++i;
        if (i >= n) return true;
        if (p[i] == '"') {
          ++i;
          break;
        }
        i += 2;
        if (i >= n) return true;
      }
    } else if (c == '{' || c == '[') {
      if (++depth > max_depth) return false;
    } else if (c == '}' || c == ']') {
      if (depth > 0) --depth;
    }
  }
  return true;
}

}  // namespace flyx::interfaces
