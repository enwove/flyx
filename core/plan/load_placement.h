// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <unordered_map>

#include "core/plan/key_set.h"
#include "core/plan/pool_layout.h"
#include "core/plan/unified_planner.h"

namespace flyx::plan {

struct LoadReservation {
  uint64_t host_peak_bytes = 0;
  uint64_t stream_arena_bytes = 0;
  uint64_t held_peak_bytes = 0;
};
void set_load_reservation(flyx_res_layout& result, const LoadReservation* hand, uint64_t decode_estimate);

// A positive model limit can only tighten a system quote. Zero forces pageable weights separately.
uint64_t pinned_budget_limit(uint64_t available, int64_t explicit_mb);

// A hand plan and the load manifest can use different object IDs. Carry only stable keys between them.
struct HandLoadPlacement {
  int pull_ahead = 0;
  int stage_ahead = 0;
  std::unordered_map<uint64_t, uint8_t> pageable;
  KeySet resident;
};

HandLoadPlacement hand_load_placement(const interfaces::ResourceManifest& manifest, const WalkPlan& walk,
                                      bool decode_known, const KeySet& decode_off_gpu);

// The pre-load context quote uses the same host allocations as placement. Once loaded, the live budget
// already accounts for the allocation granules.
uint64_t quoted_load_pinned_bytes(const UnifiedPlan& layout);

struct LoadPlacementInput {
  const interfaces::ResourceManifest& manifest;
  const std::unordered_map<uint64_t, uint64_t>& capacity;
  const KeySet& decode_off_gpu;
  const KeySet& pinned;
  const ExpertHeatTable& heat;
  const std::map<int, int>& expert_count;
  WalkOptions options{};
  PrefillBudgets budgets{};
  bool full_device_kv = false;
  int64_t explicit_pinned_mb = -1;
  // The pinned budget a copy of every weight leaves unused.  The backend reads its budget again as it pins each layer,
  // by when this process or another may have pinned more, and an expert group it finds no room for fails the load.
  uint64_t mirror_pinned_reserve = 128ull << 20;
  uint64_t dual_copy_cap_bytes = 0;  // optional W_max upper bound on dual-copy prefix (0 = bounded only by host RAM)
  const interfaces::ResourceManifest* lbl_manifest = nullptr;  // optional LBL prefill manifest for exact pinned headroom
  const HandLoadPlacement* hand = nullptr;
};

struct LoadPlacement {
  WalkPlan plan;
  WalkResult walk;
  PoolLayout pool_layout;
  KeySet pinned;
  KeySet pageable;
  KeySet dual_copy_keys;    // [0 .. D_dual): resident in GPU pool + pinned host mirror (0 D2H)
  KeySet single_copy_keys;  // [D_dual .. End]: resident in GPU pool only (0 host RAM)
  bool single_copy_experts = false;
  size_t direct_weights = 0;
  size_t dual_copy_weights = 0;
  size_t spilled = 0;
  std::string error;
};

// Pure phase-2 monotonic load placement: places decode-resident weights directly into the shared GPU pool ordered
// drafter -> head -> embed -> tail layers (N-1..0).  Where the pinned and RAM budgets hold a pinned host copy of every
// weight beside each phase's own host memory and mirror_pinned_reserve, each has one; else a dynamic dual-copy pinned
// prefix [0 .. D_dual), sized from the physical pinned/RAM headroom left beside a stage ring, and a single-copy
// protected suffix [D_dual .. End].
LoadPlacement plan_load_placement(const LoadPlacementInput& input, const UnifiedPlan* decode_plan);

// Stamp Stage 1's dual-copy prefix [0 .. D_dual) and single-copy suffix [D_dual .. End] onto a solved decode WalkPlan
// so PlanAllocator's ActiveWeightLayout and PagedRuntime agree per object.
void apply_load_ownership(const interfaces::ResourceManifest& manifest,
                          const KeySet& dual_copy_keys,
                          const KeySet& single_copy_keys, WalkPlan* walk_plan);

}  // namespace flyx::plan
