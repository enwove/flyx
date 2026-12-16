// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define FLYX_UTF8_SSE2 1
#else
#define FLYX_UTF8_SSE2 0
#endif

namespace flyx {

// Decode one UTF-8 scalar from [p, p + len) per RFC 3629 (matching utf8proc_iterate).
// Returns the byte length (1..4) and writes the code point to *cp (if non-null), or returns 0 (and -1) on invalid/truncated input.
inline size_t decode_utf8_char(const uint8_t* p, size_t len, int32_t* cp = nullptr) noexcept {
  if (len == 0) {
    if (cp) *cp = -1;
    return 0;
  }
  const uint8_t c0 = p[0];
  if (c0 < 0x80) {
    if (cp) *cp = c0;
    return 1;
  }
  if (c0 < 0xC2 || c0 > 0xF4) {
    if (cp) *cp = -1;
    return 0;
  }
  if (c0 < 0xE0) {
    if (len < 2 || (p[1] & 0xC0) != 0x80) {
      if (cp) *cp = -1;
      return 0;
    }
    if (cp) *cp = ((int32_t(c0 & 0x1F) << 6) | int32_t(p[1] & 0x3F));
    return 2;
  }
  if (c0 < 0xF0) {
    if (len < 3 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (c0 == 0xED && p[1] > 0x9F)) {
      if (cp) *cp = -1;
      return 0;
    }
    const int32_t uc = (int32_t(c0 & 0x0F) << 12) | (int32_t(p[1] & 0x3F) << 6) | int32_t(p[2] & 0x3F);
    if (uc < 0x800) {
      if (cp) *cp = -1;
      return 0;
    }
    if (cp) *cp = uc;
    return 3;
  }
  if (len < 4 || (p[1] & 0xC0) != 0x80 || (p[2] & 0xC0) != 0x80 || (p[3] & 0xC0) != 0x80 ||
      (c0 == 0xF0 && p[1] < 0x90) || (c0 == 0xF4 && p[1] > 0x8F)) {
    if (cp) *cp = -1;
    return 0;
  }
  if (cp) {
    *cp = (int32_t(c0 & 0x07) << 18) | (int32_t(p[1] & 0x3F) << 12) | (int32_t(p[2] & 0x3F) << 6) |
          int32_t(p[3] & 0x3F);
  }
  return 4;
}

// Bytes in the first Unicode scalar, or zero if missing, truncated or invalid.
inline size_t utf8_char_bytes(std::string_view text) noexcept {
  return decode_utf8_char(reinterpret_cast<const uint8_t*>(text.data()), text.size());
}

namespace detail {

inline bool is_ascii_small(const uint8_t* p, size_t n) noexcept {
  if (n >= 8) {
    uint64_t w0, w1;
    std::memcpy(&w0, p, 8);
    std::memcpy(&w1, p + n - 8, 8);
    return ((w0 | w1) & 0x8080808080808080ULL) == 0;
  }
  for (size_t i = 0; i < n; ++i)
    if (p[i] >= 0x80) return false;
  return true;
}

// Precondition: n >= 16. Returns n if all bytes in [p, p + n) are ASCII; else an offset <= first non-ASCII byte.
inline size_t ascii_prefix_floor_16(const uint8_t* p, size_t n) noexcept {
  size_t i = 0;
#if FLYX_UTF8_SSE2
  while (i + 64 <= n) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 16));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 32));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i + 48));
    if (_mm_movemask_epi8(_mm_or_si128(_mm_or_si128(v0, v1), _mm_or_si128(v2, v3))) != 0) return i;
    i += 64;
  }
  while (i + 16 <= n) {
    if (_mm_movemask_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i))) != 0) return i;
    i += 16;
  }
  return _mm_movemask_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + n - 16))) == 0 ? n : i;
#else
  while (i + 8 <= n) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w & 0x8080808080808080ULL) return i;
    i += 8;
  }
  uint64_t tail;
  std::memcpy(&tail, p + n - 8, 8);
  return (tail & 0x8080808080808080ULL) == 0 ? n : i;
#endif
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline bool valid_utf8_slow(const uint8_t* p, size_t n, size_t i, size_t* bad_offset) noexcept {
  while (i < n) {
    while (i + 8 <= n) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      if (w & 0x8080808080808080ULL) break;
      i += 8;
    }
    while (i < n && p[i] < 0x80) ++i;
    if (i >= n) break;
    do {
      const size_t step = decode_utf8_char(p + i, n - i);
      if (!step) {
        if (bad_offset) *bad_offset = i;
        return false;
      }
      i += step;
    } while (i < n && p[i] >= 0x80);
  }
  return true;
}

}  // namespace detail

inline bool is_ascii(std::string_view text) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  return n < 16 ? detail::is_ascii_small(p, n) : detail::ascii_prefix_floor_16(p, n) == n;
}

inline bool valid_utf8(std::string_view text, size_t* bad_offset = nullptr) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  if (n < 16) return detail::is_ascii_small(p, n) || detail::valid_utf8_slow(p, n, 0, bad_offset);
  const size_t i = detail::ascii_prefix_floor_16(p, n);
  return i == n || detail::valid_utf8_slow(p, n, i, bad_offset);
}

#undef FLYX_UTF8_SSE2

}  // namespace flyx
