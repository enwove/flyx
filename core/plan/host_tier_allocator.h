// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified granule-accurate 2-tier (Pinned vs Pageable) host memory allocator (Class 1).
//
// Pure C++ in core/plan: knows no CUDA headers, no model family, and no backend internals.
// Replaces separate ad-hoc Prefill and Decode Pinned/Pageable splitting logic and magic percentage caps (92%/82%/88%)
// with exact 2 MiB granule ledger accounting and benefit-per-byte prioritization.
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
  uint64_t access_bytes_per_pass = 0;  // expected host read/stage bytes per pass or round
  double pinned_benefit_ms = 0.0;      // time saved by placing in Pinned vs Pageable (staging + DDR5 relief)
  bool must_be_pinned = false;
  bool startup_critical = false;       // directly stalls step 0 if pageable
  int first_use_step = -1;
  bool staged = true;                  // a pageable copy is staged through the ring (false: no step pulls it)
  int arena_group = -1;                // optional packed-arena grouping (e.g. physical layer id for expert_groups)
  int tie_key = 0;                     // deterministic tie-breaker (e.g. expert_first or object id)
};

struct PrefillTierRequest {
  size_t num_objects = 0;
  std::vector<HostTierCandidate> candidates;
  uint64_t base_pinned_bytes = 0;           // non-candidate pinned peak + must-pin candidates
  PinnedCap pinned_budget;                  // hard pinned RAM limit (none by default)
  int pull_ahead = 1;
  uint64_t granule_bytes = 2ull << 20;
  // Optional overrides for second-pass re-pack when exact walk `stage_ring_bytes` exceeded the analytic lower bound.
  uint64_t exact_ring_bytes_override = 0;
  uint64_t locked_max_pageable_piece = 0;
};

struct PrefillTierResult {
  bool feasible = false;
  uint64_t chosen_max_pageable_piece = 0;
  uint64_t estimated_ring_bytes = 0;
  uint64_t pinned_assigned_bytes = 0;
  uint64_t pageable_assigned_bytes = 0;
  uint64_t startup_pageable_bytes = 0;
  uint64_t pageable_access_bytes = 0;
  double total_pinned_benefit_ms = 0.0;
  std::vector<int> priority_order;   // pageable-eligible candidate ids ordered highest->lowest pinned priority
  std::vector<uint8_t> is_pageable;  // size == num_objects (1 = pageable, 0 = pinned)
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
  uint64_t spilled_logical_bytes = 0;
  size_t spilled_count = 0;
  std::vector<uint8_t> is_pageable;  // size == num_objects (1 = pageable, 0 = pinned)
};

class HostTierAllocator {
 public:
  static uint64_t round_up_granule(uint64_t bytes, uint64_t granule) noexcept;

  // Analytically choose the optimal max_pageable_piece threshold M and Pinned/Pageable assignment for streamed
  // prefill objects, minimizing startup pageable traffic first, then maximizing total pinned benefit (staging +
  // DDR5 contention relief) and minimizing pageable traffic and ring footprint.
  static PrefillTierResult solve_prefill(const PrefillTierRequest& req);

  // Assign cold decode objects between Pinned and Pageable using exact granule ledger accounting (including packed
  // arena boundary granules capped per arena group), keeping highest pinned_benefit_ms/byte objects in Pinned.
  static DecodeTierResult solve_decode(const DecodeTierRequest& req);
};

}  // namespace flyx::plan
