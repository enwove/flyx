// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device room a decode round's pageable expert stage takes (bind_weights.cpp stage_pageable_decode_experts): the
// routed expert groups of one MoE layer that the decode plan left in pageable host RAM (HostTier::pageable,
// planned_host_pageable), each copied to the next 256-byte boundary of one model-wide buffer that every layer of the
// round reuses in turn (stream-ordered: a layer's copies follow the previous layer's kernels on the round's stream).
// Plain C++: tested without a GPU (tests/backends/cuda/prefill_resources_test.cpp).
//
// The buffer is held from the first round that stages until a decode publish leaves no pageable group (then freed),
// across prefill phases between (freeing it there would regrow it in the next decode after that decode's budget read
// the device's free bytes with it gone).  It grows only when a round packs more than it holds, and then straight to
// the layer's bound for the round's pairs (the min(pairs, groups) largest pageable slabs): one growth for each wider
// round, never the whole model's worst case up front and never a creep of a few MiB per new routing.
#pragma once

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

namespace flyx::cuda::paged {

constexpr size_t pageable_stage_align(size_t n) { return (n + 255u) & ~size_t(255u); }

// Where the stage's packing ends after one more group of `slab` bytes placed at the next boundary past `off`.
constexpr size_t pageable_stage_next(size_t off, size_t slab) { return pageable_stage_align(off) + slab; }

// The most a round of `pairs` routed pairs can pack for a layer whose pageable groups hold `slabs` bytes each: its
// min(pairs, groups) largest slabs, each 256-aligned (an upper bound on the packed end of any routing order).
inline size_t pageable_stage_bound(std::vector<size_t> slabs, int pairs) {
  if (pairs <= 0 || slabs.empty()) return 0;
  const size_t take = std::min(slabs.size(), size_t(pairs));
  std::partial_sort(slabs.begin(), slabs.begin() + std::ptrdiff_t(take), slabs.end(), std::greater<size_t>());
  size_t sum = 0;
  for (size_t i = 0; i < take; ++i) {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    const size_t a = slabs[i] > kMax - 255u ? kMax : pageable_stage_align(slabs[i]);
    sum = a > kMax - sum ? kMax : sum + a;
  }
  return sum;
}

// The bytes the buffer holds after a round that packs `need`: what it holds when that suffices (reuse), else the
// layer's `bound` for the round's pairs (never less than `need`).
constexpr size_t pageable_stage_capacity(size_t held, size_t need, size_t bound) {
  return need <= held ? held : std::max(need, bound);
}

}  // namespace flyx::cuda::paged
