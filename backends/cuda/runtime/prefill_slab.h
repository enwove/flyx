// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <vector>

namespace flyx::cuda {

// Keep every handle until all unmaps succeed, so a refusal can leave the same address range mapped.
template <typename Unmap, typename Restore>
auto unmap_prefill_tail(size_t want, size_t have, Unmap unmap, Restore restore) -> decltype(unmap(want)) {
  using Result = decltype(unmap(want));
  for (size_t i = want; i < have; ++i) {
    const Result result = unmap(i);
    if (result == Result{}) continue;
    if (i > want) restore(want, i);
    return result;
  }
  return Result{};
}

template <typename Release>
void reclaim_prefill_tail(std::vector<unsigned long long>& kept, size_t keep, Release release) {
  // A refused release leaves a reusable, still charged prefix for the next reclaim or grow.
  while (kept.size() > keep) {
    if (kept.back() && !release(kept.back())) return;
    kept.pop_back();
  }
}

}  // namespace flyx::cuda
