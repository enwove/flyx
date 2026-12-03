// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace flyx::kv_storage {

// Only single-layer target caches of the same row size can share device staging.
constexpr bool tier_candidate(int layers, bool draft, int window, bool indexed) {
  return layers == 1 && !draft && window == 0 && !indexed;
}

constexpr uint64_t row_bytes(int heads, int head_dim, bool fp8) { return uint64_t(heads) * head_dim * (fp8 ? 1 : 2); }

constexpr int qsa_sink(int group, int keep) { return (keep + 1) * group; }

// The compact storage omits the two shared padding words of HD256 three-bit codes.
constexpr int hosted_copy_words(int words, int head_dim, int bits, bool compact) {
  return compact && head_dim == 256 && bits == 3 ? 24 : words;
}

// Distribute the hosted copies evenly in layer order.
constexpr bool hosted_copy_at(int index, int copies, int hosted) {
  return int64_t(index + 1) * hosted / copies > int64_t(index) * hosted / copies;
}

}  // namespace flyx::kv_storage
