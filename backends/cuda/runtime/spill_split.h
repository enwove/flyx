// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which of a session's K/V layers in host memory leave pinned for pageable memory (kv_tier_plan.h): as few as bring
// it within its pinned budget, spread evenly over the layers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda {

// Whether layer `at` of `layers` is one of the `count` that spill.
constexpr bool spills_at(int at, int layers, int count) {
  if (count <= 0) return false;
  return count >= layers || (at + 1) * count / layers > at * count / layers;
}

// What a layer keeps pinned, and what it takes instead once it spills: the drain of its rounds' rows.
struct SpillBytes {
  uint64_t pinned = 0, drain = 0;
};

// How many layers spill where `always` bytes are pinned whatever happens and `gather` once any layer spills: 0 where
// all fit pinned, every layer where no number fits.
inline int fewest_spilled(const std::vector<SpillBytes>& layers, uint64_t always, uint64_t gather, uint64_t budget) {
  const int n = int(layers.size());
  for (int count = 0; count <= n; ++count) {
    uint64_t need = always + (count > 0 ? gather : 0);
    for (int i = 0; i < n; ++i) need += spills_at(i, n, count) ? layers[size_t(i)].drain : layers[size_t(i)].pinned;
    if (need <= budget) return count;
  }
  return n;
}

}  // namespace flyx::cuda
