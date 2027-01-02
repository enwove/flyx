// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Granule maps of an object's span (pure C++, no CUDA): which granules a set of byte spans touches, and the byte runs
// of granules that pass a test, as the paged runtime's holds, trims and phase switches walk them.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda::paged {

struct GranuleRange {
  size_t first_g = 0;
  size_t end_g = 0;
};

// The granules of `gran` bytes that bytes [offset, offset + bytes) touch.
inline GranuleRange granules_of(size_t offset, size_t bytes, size_t gran) {
  return {offset / gran, (offset + bytes + gran - 1) / gran};
}

// Marks the granules of `gran` bytes that bytes [offset, offset + bytes) touch, those past the map left out.  Whether
// it marked any.
inline bool mark_granules(std::vector<uint8_t>& map, size_t offset, size_t bytes, size_t gran) {
  const size_t g0 = offset / gran;
  const size_t g1 = std::min(map.size(), (offset + bytes + gran - 1) / gran);
  for (size_t g = g0; g < g1; ++g) map[g] = 1;
  return g0 < g1;
}

// Each maximal run of granules in [g0, g1) whose granule passes `in(g)`, as emit(lo, len) in bytes: its end clipped
// to `cap` bytes (the object's span), a run left empty by the clip skipped.
template <class In, class Emit>
void for_each_granule_run(size_t g0, size_t g1, size_t gran, size_t cap, In&& in, Emit&& emit) {
  for (size_t g = g0; g < g1;) {
    if (!in(g)) {
      ++g;
      continue;
    }
    const size_t r0 = g;
    while (g < g1 && in(g)) ++g;
    const size_t lo = r0 * gran;
    const size_t hi = std::min(g * gran, cap);
    if (hi > lo) emit(lo, hi - lo);
  }
}

}  // namespace flyx::cuda::paged
