// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure C++ shared-phase-pool slot layout solver (zero CUDA dependencies):
//   - Deterministic 5-zone cold baseline ordering (low drafter/KV/large-expert overlap zones, protected interior
//     shared head/dense zone, small-expert tail slab).
//   - O(delta) in-place slot reuse on live decode pool updates: keeps every unchanged object at its exact previous
//     (offset, bytes), fills exact 1x and k-multiple interior holes, runs Stage 1 interior hole-closing + Stage 1b
//     lockstep slab-boundary/tail transfer + Stage 2 boundary compaction under a 3-tier ceiling (strict -> hint ->
//     soft) before falling back to a full repack.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace flyx::cuda::paged {

struct SharedPoolSlot {
  int tid = -1;
  size_t offset = 0;
  size_t bytes = 0;
};

struct SharedPoolItem {
  int tid = -1;
  size_t bytes = 0;
  // Monotonic eviction tiers: 0=drafter, 1=head/kv/embed, 2..5=pinned movable, 6=pageable, 7=single_copy protected.
  uint8_t zone = 4;
  // Secondary monotonic tie-breaker within a zone (e.g., reverse layer order so tail layers sit at low offsets).
  uint64_t order_key = 0;
};

struct SharedPoolParams {
  size_t base_offset = 0;
  size_t granule_bytes = size_t(2) << 20;
  size_t ceiling_hint = 0;
  size_t max_soft_ceiling = std::numeric_limits<size_t>::max();
};

class SharedPoolAllocator {
 public:
  // Solve deterministic 256-byte-aligned slot placements for `items` inside [base_offset, ...).
  // When `prev_layout` is non-null and non-empty, preserves unchanged slots in place whenever feasible under
  // strict -> hint -> soft ceilings. Returns true if solved in place without a full repack, false on fresh pack.
  static bool solve(const std::vector<SharedPoolItem>& items,
                    const std::unordered_map<int, SharedPoolSlot>* prev_layout, const SharedPoolParams& params,
                    std::unordered_map<int, SharedPoolSlot>* out_layout, size_t* out_end_bytes);
};

}  // namespace flyx::cuda::paged
