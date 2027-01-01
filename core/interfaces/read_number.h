// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A number given as text: a flag's value, an option's, a field of a system file.
#pragma once

#include <charconv>
#include <string_view>
#include <system_error>

namespace flyx::interfaces {

// All of `text` as one number: digits, after a '-' where T is signed (no '+', no blanks); decimal or exponent form
// where T is floating.  False, and *out as it was, where `text` is anything else or a value T does not hold.
template <class T>
bool read_number(std::string_view text, T* out) {
  T v{};
  const char* const end = text.data() + text.size();
  const auto r = std::from_chars(text.data(), end, v);
  if (text.empty() || r.ec != std::errc{} || r.ptr != end) return false;
  *out = v;
  return true;
}

}  // namespace flyx::interfaces
