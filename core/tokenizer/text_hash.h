// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The hashes of the tokenizer's tables (flat_table.h).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace flyx {

inline uint64_t mix_bits(uint64_t x) noexcept {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  return x;
}

// A text of up to 4 bytes in one word.
inline uint32_t pack_text(std::string_view s) noexcept {
  const auto at = [&](size_t i) { return uint32_t(static_cast<unsigned char>(s[i])) << (8 * i); };
  switch (s.size()) {
    case 0: return 0;
    case 1: return at(0);
    case 2: return at(0) | at(1);
    case 3: return at(0) | at(1) | at(2);
    default: return at(0) | at(1) | at(2) | at(3);
  }
}

inline uint32_t fold_hash(uint64_t h) noexcept { return static_cast<uint32_t>(h ^ (h >> 32)); }

inline uint32_t hash_text(std::string_view s) noexcept {
  const char* p = s.data();
  size_t n = s.size();
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t(n) * 0xbf58476d1ce4e5b9ULL);
  for (; n >= 8; p += 8, n -= 8) {
    uint64_t w;
    std::memcpy(&w, p, 8);
    h = (h ^ w) * 0x94d049bb133111ebULL;
    h ^= h >> 31;
  }
  if (n >= 4) {
    uint32_t w;
    std::memcpy(&w, p, 4);
    h = (h ^ w) * 0x94d049bb133111ebULL;
    h ^= h >> 31;
    p += 4;
    n -= 4;
  }
  return fold_hash(mix_bits(h ^ pack_text({p, n})));
}

}  // namespace flyx
