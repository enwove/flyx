// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <unordered_map>
#include <unordered_set>

#include "core/plan/unified_planner.h"

namespace flyx::plan {

// The calibration pass can have a smaller arena than a serving request.
struct LoadPrefillRows {
  int explicit_chunk;
  int max_prefill;
  int calibration_rows;
  int requested_limit = 0;
  int alignment = 1;
  int seed_limit = 0;
};
int load_prefill_rows(LoadPrefillRows rows);

enum class InitialPrefill { skip, place, retain };
InitialPrefill initial_prefill(const UnifiedPlan& candidate, bool timing, int target_rows, uint64_t decode_estimate);

bool fits_decode_pool(const UnifiedPlan& prefill, uint64_t decode_peak);
enum class LoadPrefillAction { decode, solve, reuse };
LoadPrefillAction load_prefill_action(const UnifiedPlan* retained, bool bytes_changed, uint64_t decode_peak,
                                      uint64_t pin_use, uint64_t pin_cap);

struct LoadReservation {
  uint64_t host_peak_bytes;
  uint64_t stream_arena_bytes;
  uint64_t held_peak_bytes;
};
void set_load_reservation(flyx_resource_plan& result, const LoadReservation* hand,
                          const UnifiedPlan* initial, uint64_t decode_estimate);

int64_t load_decode_context(int max_ctx);

// A positive model limit can only tighten a system quote. Zero forces pageable weights separately.
uint64_t pinned_budget_limit(uint64_t available, int64_t explicit_mb);

size_t place_initial_experts(const interfaces::ResourceManifest& load, const UnifiedPlan& prefill,
                             const std::unordered_map<uint64_t, uint64_t>& capacity,
                             const WalkOptions& options, uint64_t device_room, WalkPlan& placement);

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
  uint64_t device_total = 0;
  int max_ctx = 0;
  bool full_device_kv = false;
  bool decode_known = false;
  bool row_results = false;
  bool feature_taps = false;
  bool allow_promotion = false;
  int64_t explicit_pinned_mb = -1;
  const HandLoadPlacement* hand = nullptr;
};

// Fixed residents must already be visible to the prefill solve that prices the first disk sweep.
std::unordered_set<uint64_t> load_resident_keys(const LoadPlacementInput& input);

// Session headroom reserved when solving the pre-pack target prefill layout whose host tiers freeze at load.
PrefillBudgets load_prefill_solve_budgets(const LoadPlacementInput& input, PrefillBudgets raw);

struct LoadPlacement {
  WalkPlan plan;
  WalkResult walk;
  std::unordered_set<uint64_t> pinned;
  std::unordered_set<uint64_t> pageable;
  bool single_copy_experts = false;
  size_t initial_groups = 0;
  size_t promoted = 0;
  size_t spilled = 0;
  std::string error;
};

// Pure phase-2 placement. No file or backend access, and no changes to the input on refusal.
LoadPlacement plan_load_placement(const LoadPlacementInput& input, const std::unordered_set<uint64_t>& residents,
                                  const UnifiedPlan* first_prefill, uint64_t prefill_device_room);

}  // namespace flyx::plan
