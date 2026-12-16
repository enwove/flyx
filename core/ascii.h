// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Locale-independent ASCII case-folding and comparison helpers shared across core/ and apps/.
#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace flyx {

inline unsigned char ascii_lower_byte(unsigned char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<unsigned char>(c + ('a' - 'A')) : c;
}

inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(ascii_lower_byte(static_cast<unsigned char>(c)));
  return out;
}

inline bool ascii_iequals_prefix(std::string_view s, std::string_view prefix) noexcept {
  if (s.size() < prefix.size()) return false;
  for (size_t i = 0; i < prefix.size(); ++i)
    if (ascii_lower_byte(static_cast<unsigned char>(s[i])) != ascii_lower_byte(static_cast<unsigned char>(prefix[i])))
      return false;
  return true;
}

inline bool ascii_iequals_suffix(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() && ascii_iequals_prefix(s.substr(s.size() - suffix.size()), suffix);
}

inline bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
  return a.size() == b.size() && ascii_iequals_prefix(a, b);
}

}  // namespace flyx
