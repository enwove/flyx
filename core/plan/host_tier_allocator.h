// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which cold host copies of a decode layout stay pinned and which go to pageable memory: an exact ledger of granules,
// filled by the time a pinned byte saves.
//
// Pure C++ in core/plan: knows no CUDA headers, no model family, and no backend internals.
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "core/plan/pinned_cap.h"

namespace flyx::plan {

struct HostTierCandidate {
  int id = -1;
  uint64_t logical_bytes = 0;
  uint64_t aligned_granule_bytes = 0;  // ceil(logical_bytes / granule) * granule (computed if 0)
  double pinned_benefit_ms = 0.0;      // time saved by placing in Pinned vs Pageable (staging + DDR5 relief)
  bool must_be_pinned = false;
  int arena_group = -1;                // optional packed-arena grouping (e.g. physical layer id for expert_groups)
  int tie_key = 0;                     // deterministic tie-breaker (e.g. expert_first or object id)
};

struct DecodeTierRequest {
  size_t num_objects = 0;
  std::vector<HostTierCandidate> candidates;  // non-resident host_read candidates eligible to spill to Pageable
  uint64_t non_candidate_pinned_bytes = 0;    // exact pinned bytes held by KV / non-candidate objects
  PinnedCap pinned_budget;                    // hard pinned RAM limit (none by default)
  uint64_t granule_bytes = 2ull << 20;
  // Worst-case extra shared boundary granules per scattered pinned object inside a packed host arena (1 for 2 MiB
  // packed expert arenas, 0 for dedicated per-object allocations). Per-group totals are capped by
  // `arena_group_max_bytes` so contiguous/full groups incur zero overestimate.
  uint64_t packed_boundary_granules_per_obj = 1;
  std::vector<std::pair<int, uint64_t>> arena_group_max_bytes;
};

struct DecodeTierResult {
  bool all_fit_pinned = true;
  uint64_t accounted_pinned_bytes = 0;
  size_t spilled_count = 0;
  std::vector<uint8_t> is_pageable;  // size == num_objects (1 = pageable, 0 = pinned)
};

class HostTierAllocator {
 public:
  static uint64_t round_up_granule(uint64_t bytes, uint64_t granule) noexcept;

  // Assign cold decode objects between Pinned and Pageable using exact granule ledger accounting (including packed
  // arena boundary granules capped per arena group), keeping highest pinned_benefit_ms/byte objects in Pinned.
  static DecodeTierResult solve_decode(const DecodeTierRequest& req);
};

}  // namespace flyx::plan
