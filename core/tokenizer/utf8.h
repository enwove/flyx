// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string_view>

#include "utf8proc.h"

namespace flyx {

// Bytes in the first Unicode scalar, or zero if missing, truncated or invalid.
inline size_t utf8_char_bytes(std::string_view text) {
  if (text.empty()) return 0;
  if (static_cast<unsigned char>(text.front()) < 0x80) return 1;
  utf8proc_int32_t cp;
  const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                  static_cast<utf8proc_ssize_t>(text.size()), &cp);
  return n > 0 ? static_cast<size_t>(n) : 0;
}

inline bool valid_utf8(std::string_view text, size_t* bad_offset = nullptr) {
  for (size_t i = 0; i < text.size();) {
    const size_t n = utf8_char_bytes(text.substr(i));
    if (!n) {
      if (bad_offset) *bad_offset = i;
      return false;
    }
    i += n;
  }
  return true;
}

}  // namespace flyx
