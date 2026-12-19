// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The device stage a decode round copies its routed pageable expert groups through (plain C++, no vendor headers):
// the one formula the planner prices (core/plan/formula/footprint.h) and the backend sizes its buffer by
// (backends/cuda/runtime/paged/pageable_stage.h), so the bytes a plan is admitted with are the bytes the publish takes.
//
// A layer whose expert groups the decode plan left in pageable host RAM (host_read, HostTier::pageable) cannot read
// them over PCIe in place: each round copies the groups its rows routed to into one model-wide device buffer, each at
// the next 256-byte boundary, and the layer's kernels read them there.  Layers run one after another on the round's
// stream, so the buffer holds one layer's groups at a time: its size is the largest layer's need, never a sum.
//
// A round of R rows routes R x top_k pairs, so it touches at most min(R x top_k, groups) distinct pageable groups of
// a layer; the largest that many slabs, each 256-aligned, bound every routing order's packed end
// (pageable_stage_bound).  Resident, pinned or CPU-computed groups take no room here.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace flyx::interfaces::pageable_stage {

constexpr uint64_t kAlignBytes = 256;

constexpr uint64_t align(uint64_t n) {
  return n > std::numeric_limits<uint64_t>::max() - (kAlignBytes - 1)
             ? std::numeric_limits<uint64_t>::max()
             : (n + kAlignBytes - 1) / kAlignBytes * kAlignBytes;
}

// Where the packing ends after one more group of `slab` bytes placed at the next boundary past `off` (saturating).
constexpr uint64_t next(uint64_t off, uint64_t slab) {
  const uint64_t a = align(off);
  return slab > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + slab;
}

// The routed pairs a round of `rows` rows makes in a layer of `top_k` experts per row; 0 when either is not positive.
constexpr int64_t round_pairs(int rows, int top_k) {
  return rows <= 0 || top_k <= 0 ? 0 : int64_t(rows) * int64_t(top_k);
}

// The most a round of `pairs` routed pairs packs for a layer whose pageable groups hold `slabs` bytes each: the
// min(pairs, groups) largest slabs, each 256-aligned.  A negative `pairs` is a round of unknown width: every group.
inline uint64_t bound(std::vector<uint64_t> slabs, int64_t pairs) {
  if (pairs == 0 || slabs.empty()) return 0;
  const size_t take = pairs < 0 ? slabs.size() : size_t(std::min<uint64_t>(slabs.size(), uint64_t(pairs)));
  std::partial_sort(slabs.begin(), slabs.begin() + std::ptrdiff_t(take), slabs.end(), std::greater<uint64_t>());
  uint64_t sum = 0;
  for (size_t i = 0; i < take; ++i) {
    const uint64_t a = align(slabs[i]);
    sum = a > std::numeric_limits<uint64_t>::max() - sum ? std::numeric_limits<uint64_t>::max() : sum + a;
  }
  return sum;
}

}  // namespace flyx::interfaces::pageable_stage
