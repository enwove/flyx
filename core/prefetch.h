// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Cache prefetch hints for hash-table probes in core/ (the tokenizer's tables, the GGUF reader's vocabulary index).
// A hint only: what the program computes is the same with or without it.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#if defined(_MSC_VER) && !defined(__clang__) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace flyx {

// The line at `p` is about to be read (prefetch_read) or written (prefetch_write), and kept in the cache a while
// (locality 1).  MSVC's one hint for both brings the line to every level.
inline void prefetch_read(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 0, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
  (void)p;
#endif
}

inline void prefetch_write(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(p, 1, 1);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0);
#else
  (void)p;
#endif
}

// use(i, prepare(i)) for each i below n in turn, each prepare some items before its use: the lines it asks for have
// come by then.
template <class Prepare, class Use>
void look_ahead(size_t n, Prepare&& prepare, Use&& use) {
  constexpr size_t kAhead = 16;
  std::array<decltype(prepare(size_t{0})), kAhead> ready{};
  for (size_t i = 0; i < std::min(n, kAhead); ++i) ready[i] = prepare(i);
  for (size_t i = 0; i < n; ++i) {
    const auto item = ready[i % kAhead];
    if (i + kAhead < n) ready[i % kAhead] = prepare(i + kAhead);
    use(i, item);
  }
}

}  // namespace flyx
