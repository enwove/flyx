// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <unordered_map>
#include <unordered_set>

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

struct LoadDecodeKeys {
  std::unordered_set<uint64_t> pinned;
  std::unordered_set<uint64_t> off_gpu;
};

// Project a backend's existing decode layout. Preserve explicit expert choices when heat is null.
LoadDecodeKeys load_decode_keys(const interfaces::ResourceManifest& manifest, WalkPlan walk,
                                const ExpertHeatTable* heat);

// A hand plan and the load manifest can use different object IDs. Carry only stable keys between them.
struct HandLoadPlacement {
  int pull_ahead = 0;
  int stage_ahead = 0;
  std::unordered_map<uint64_t, uint8_t> pageable;
  std::unordered_set<uint64_t> resident;
};

HandLoadPlacement hand_load_placement(const interfaces::ResourceManifest& manifest, const WalkPlan& walk,
                                      bool decode_known, const std::unordered_set<uint64_t>& decode_off_gpu);

struct LoadPlacementInput {
  const interfaces::ResourceManifest& manifest;
  const std::unordered_map<uint64_t, uint64_t>& capacity;
  const std::unordered_set<uint64_t>& decode_off_gpu;
  const std::unordered_set<uint64_t>& pinned;
  const ExpertHeatTable& heat;
  const std::map<int, int>& expert_count;
  WalkOptions options{};
  PrefillBudgets budgets{};
  bool full_device_kv = false;
  int64_t explicit_pinned_mb = -1;
  uint64_t dual_copy_cap_bytes = 0;  // optional W_max upper bound on dual-copy prefix (0 = bounded only by host RAM)
  const interfaces::ResourceManifest* lbl_manifest = nullptr;  // optional LBL prefill manifest for exact pinned headroom
  const HandLoadPlacement* hand = nullptr;
};

struct LoadPlacement {
  WalkPlan plan;
  WalkResult walk;
  PoolLayout pool_layout;
  std::unordered_set<uint64_t> pinned;
  std::unordered_set<uint64_t> pageable;
  std::unordered_set<uint64_t> dual_copy_keys;    // [0 .. D_dual): resident in GPU pool + pinned host mirror (0 D2H)
  std::unordered_set<uint64_t> single_copy_keys;  // [D_dual .. End]: resident in GPU pool only (0 host RAM)
  bool single_copy_experts = false;
  size_t direct_weights = 0;
  size_t dual_copy_weights = 0;
  size_t spilled = 0;
  std::string error;
};

// Pure phase-2 monotonic load placement: places decode-resident weights directly into the shared GPU pool ordered
// drafter -> head -> embed -> tail layers (N-1..0), assigning a dynamic dual-copy pinned prefix [0 .. D_dual) sized
// from remaining physical pinned/RAM headroom and a single-copy protected suffix [D_dual .. End].
LoadPlacement plan_load_placement(const LoadPlacementInput& input, const UnifiedPlan* decode_plan);

// Stamp Stage 1's dual-copy prefix [0 .. D_dual) and single-copy suffix [D_dual .. End] onto a solved decode WalkPlan
// so PlanAllocator's ActiveWeightLayout and PagedRuntime agree per object.
void apply_load_ownership(const interfaces::ResourceManifest& manifest,
                          const std::unordered_set<uint64_t>& dual_copy_keys,
                          const std::unordered_set<uint64_t>& single_copy_keys, WalkPlan* walk_plan);

}  // namespace flyx::plan
