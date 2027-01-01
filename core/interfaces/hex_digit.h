// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The value of a hexadecimal digit.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace flyx::interfaces {

inline constexpr std::array<int8_t, 256> kHexDigit = [] {
  std::array<int8_t, 256> t{};
  t.fill(-1);
  for (int d = 0; d < 16; ++d) t[size_t("0123456789abcdef"[d])] = t[size_t("0123456789ABCDEF"[d])] = int8_t(d);
  return t;
}();

// -1 for any other byte.
constexpr int hex_digit(unsigned char c) { return kHexDigit[c]; }

}  // namespace flyx::interfaces
