// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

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

inline bool is_ascii(std::string_view text) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  size_t i = 0;
  const size_t n = text.size();
  while (i + 8 <= n) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    if (w & 0x8080808080808080ULL) return false;
    i += 8;
  }
  while (i < n) {
    if (p[i] >= 0x80) return false;
    ++i;
  }
  return true;
}

inline bool valid_utf8(std::string_view text, size_t* bad_offset = nullptr) noexcept {
  const auto* p = reinterpret_cast<const uint8_t*>(text.data());
  const size_t n = text.size();
  size_t i = 0;
  while (i < n) {
    while (i + 8 <= n) {
      uint64_t w;
      std::memcpy(&w, p + i, 8);
      if (w & 0x8080808080808080ULL) break;
      i += 8;
    }
    while (i < n && p[i] < 0x80) ++i;
    if (i >= n) break;
    const size_t step = decode_utf8_char(p + i, n - i);
    if (!step) {
      if (bad_offset) *bad_offset = i;
      return false;
    }
    i += step;
  }
  return true;
}

}  // namespace flyx
