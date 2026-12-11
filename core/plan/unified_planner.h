// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified 2D offload planner (height = layers, width = expert groups, plus batch shape & KV/state placement).
//
// Design invariants:
//   - One planner for every step (prefill, continuation prefill, chunked prefill, decode, speculative verify).
//   - No output-length horizon heuristics: every step prices transition from current layout -> P -> R_home(post_ctx),
//     where R_home(post_ctx) is the canonical steady-state 2D decode layout for the context after this step.
//   - Steady decode steps where current layout == R_home hit the fast-path cache in microseconds (0 moves, 0 walk).
//   - Pure C++ in core/plan: knows no model family, no backend internals, and no wall clock.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/interfaces/kv_indexer.h"
#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/expert_heat.h"
#include "core/plan/hand_plan.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"

namespace flyx::plan {

// One layer's 2D residency summary: dense_on_device (height axis) x resident_experts (width axis),
// including exact logical expert IDs when per-expert residency/hotness ranking is active.
struct LayerResidency2D {
  int physical_layer = -1;
  bool dense_on_device = true;
  int resident_experts = 0;
  int total_experts = 0;
  bool cold_on_cpu = false;  // true when cold experts use ObjectLocation::host_compute instead of host_read
  std::vector<int> resident_expert_ids;  // logical expert IDs resident on GPU (ordered hot -> cold)
  std::vector<int> host_expert_ids;      // logical expert IDs on host (ordered hot -> cold)
};

// Describes one step's work submitted to the unified execution loop.
struct WorkBatch {
  int rows = 1;                    // tokens processed in this step (e.g. 32768, 128000, 1, or 1+draft_k)
  int64_t pos_begin = 0;           // session KV position before this step (e.g. 65536 for 64K continuation)
  int64_t max_ctx = 0;             // session KV capacity
  uint64_t session_id = 0;         // active session id for ObjectScope::session binding
  int round_width = 0;             // drafts verified in this round (0 for plain 1-token decode or wide pass)
  bool is_decode_round = false;    // true for steady narrow decode/speculative rounds; false for wide prompt passes
  bool kv_fp8 = true;
  bool kv_draft = false;           // model/session supports a sparse KV indexer (e.g. 2-bit draft KV)
  std::optional<interfaces::KvIndexerSpec> kv_indexer;  // indexer-agnostic parameters (nullopt -> generic defaults)
  std::optional<bool> force_kv_indexed;  // nullopt = auto planner choice; false = force exact; true = force indexed
  bool speculation = false;
  bool allow_host_compute = false; // true when backend supports CPU cold experts on paged host slabs
  bool force_host_compute = false; // true when caller explicitly requested CPU cold experts (e.g. expert_hybrid=1)
  int expert_group_size = 8;       // configurable leaf unit G (e.g. 8 or 16 experts/group)

  int64_t post_ctx() const { return std::max<int64_t>(pos_begin + std::max(rows, 0), 1); }
};

// Read-only snapshot of live runtime residency and real memory budgets fed into UnifiedPlanner.
struct RuntimeStateSnapshot {
  PrefillBudgets budgets;
  uint64_t active_layout_hash = 0;
  int active_phase = -1;  // 0 = streamed/prefill, 1 = steady/decode, -1 = none
  bool active_kv_indexed = false;  // current active decode KV indexing mode (used for switch hysteresis)
  std::vector<LayerResidency2D> current_layers;
  uint32_t active_classes_mask = ~0u;
  std::optional<VmmCostModel> vmm_cost;
  int max_prefill_rows = 16384;
  int min_shape_rows = 512;
  bool allow_layer_by_layer = true;
  bool include_lent_in_arena = true;
  uint64_t held_granule_bytes = 2ull << 20;
  bool host_tiers_fixed = false;
  std::unordered_set<uint64_t> fixed_host_pageable_keys;
  // Session-permanent resident weight keys (no host copy): must remain Keep::resident across every phase.
  std::unordered_set<uint64_t> session_resident_keys;
  // Resident weight keys of the previous steady decode layout (already valid in shared-pool high_zone or
  // tail_preload), used for physics-derived swap hysteresis when prompt expert heat refreshes decode residency.
  std::unordered_set<uint64_t> prev_decode_resident_keys;
  // Optional steady-state decode budgets for R_home so wide prefill solves R_home against the exact decode budget.
  std::optional<PrefillBudgets> home_budgets;
};

// Complete output of UnifiedPlanner::plan(): residency, 2D shape, per-object locations, and cost breakdown.
struct UnifiedPlan {
  bool ok = false;
  std::string error;
  bool is_steady_home = false;
  bool cache_hit = false;
  bool kv_indexed = false;  // true when steady decode uses KV indexer (e.g. 2-bit Strata) + sparse global KV refine
  uint64_t layout_hash = 0;
  int phase = 0;  // 0 = streamed/wide pass, 1 = steady/decode
  HandPlanShape shape;
  std::vector<LayerResidency2D> layers;  // per physical/logical layer 2D summary
  WalkPlan walk_plan;
  WalkResult walk_result;
  // Optional shared manifest and request metadata produced during planning so PlanAllocator can reuse them without
  // rebuilding an identical 3,000-object manifest or re-walking an unchanged WalkPlan.
  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  interfaces::ManifestRequest manifest_req;
  uint32_t walk_arena_mask = 0;
  bool walk_include_lent = false;
  uint64_t walk_granule_bytes = 0;
  std::vector<interfaces::ObjectLocation> object_locations;
  std::unordered_set<uint64_t> resident_keys;
  std::unordered_set<uint64_t> host_read_keys;
  std::unordered_set<uint64_t> host_compute_keys;
  std::unordered_set<uint64_t> off_gpu_keys;
  uint64_t held_peak_bytes = 0;
  HandPlan hand_plan;
  double move_in_ms = 0.0;
  double exec_ms = 0.0;
  double move_home_ms = 0.0;
  double total_cost_ms = 0.0;
};

// Callbacks connecting UnifiedPlanner to a model's manifest & per-step work without leaking models/ into core/plan/.
using BuildManifestForRequestFn = std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)>;
using EstimateWorkForStepFn =
    std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step_idx, int rows, int64_t ctx_pos)>;
using BudgetForShapeQueryFn = std::function<std::optional<PrefillBudgets>(const HandPlanShape&)>;

struct PlanRequest {
  const interfaces::BoundModelTree* bound_model = nullptr;
  RuntimeStateSnapshot state;
  const HardwareSpeeds* speeds = nullptr;
  const ExpertHeatTable* expert_heat = nullptr;  // optional per-expert hotness table (prior + online prompt/decode)
  WorkBatch work;
  BuildManifestForRequestFn build_manifest;
  EstimateWorkForStepFn estimate_step_work;
  BudgetForShapeQueryFn budget_for_shape;
  const HandPlan* hand_plan_override = nullptr;  // optional --resource-plan-file or --shape-* hand plan
  std::vector<HandPlanShape> candidate_shapes;   // optional explicit candidate shapes
  std::string model_name;
};

// Deterministic 64-bit hash of a WalkPlan + shape + active_classes_mask (+ kv_indexed) for fast cache lookup.
uint64_t compute_plan_layout_hash(const interfaces::ResourceManifest& manifest, const WalkPlan& wp,
                                  const HandPlanShape& shape, int phase, uint32_t active_classes_mask,
                                  bool kv_indexed = false);

// Result of competitive Ski-Rental evaluation for mid-decode expert residency rebalancing.
struct RebalanceEval {
  int added_experts = 0;
  int evicted_experts = 0;
  uint64_t added_bytes = 0;
  uint64_t evicted_bytes = 0;
  double swap_cost_ms = 0.0;        // H2D + D2H + VMM + CUDA graph recapture cost
  double saving_per_round_ms = 0.0; // expected cold-expert ms saved per decode round under updated heat
  double cur_hit_rate = 0.0;        // expected routing hit rate of current active layout under updated heat
  double new_hit_rate = 0.0;        // expected routing hit rate of candidate layout under updated heat
  bool worth_swapping = false;      // 2-competitive Ski-Rental decision (pure physics, zero output oracle)
};

// Pure-math 2-competitive Ski-Rental check comparing current active resident experts against a freshly solved
// candidate steady layout under updated per-expert heat.
RebalanceEval evaluate_mid_decode_rebalance(
    const std::vector<LayerResidency2D>& cur_layers, const UnifiedPlan& cand_plan,
    const interfaces::ResourceManifest& manifest, const ExpertHeatTable& heat, const HardwareSpeeds& speeds,
    const std::unordered_set<uint64_t>& pageable_keys, int dec_rows, int64_t active_ctx,
    const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds, double remaining_rounds_cap,
    double graph_recapture_ms = 5.0);

class UnifiedPlanner {
 public:
  // Solve (or hit cache for) the canonical steady-state 2D decode layout R_home at `post_ctx`.
  // Pure walk-based 2D optimization: keeps height (dense + KV + recurrent + drafter) resident first,
  // then fills remaining VRAM width-wise across expert_group leaves, assigning cold groups to
  // ObjectLocation::host_compute (CPU) or ObjectLocation::host_read (GPU direct PCIe).
  // Set `use_cache = false` for read-only speculative/preview solves so home_cache_ is never polluted.
  UnifiedPlan solve_steady_layout(const PlanRequest& req, int64_t post_ctx, bool use_cache = true);

  // Main unified entry point:
  //   min [ move(state.current -> P) + exec(P, work) + move(P -> R_home(post_ctx)) ]
  // Returns cached R_home in microseconds on steady decode rounds when state already matches R_home.
  UnifiedPlan plan(const PlanRequest& req);

  // Drop cached R_home and solved wide plans (e.g., after model reload or option change).
  void clear_cache();

  uint64_t home_cache_hits() const { return home_cache_hits_; }
  uint64_t home_cache_misses() const { return home_cache_misses_; }
  uint64_t wide_cache_hits() const { return wide_cache_hits_; }
  uint64_t wide_cache_misses() const { return wide_cache_misses_; }

 private:
  struct HomeCacheKey {
    int64_t ctx_bucket = 0;
    int64_t max_ctx = 0;
    uint64_t device_budget = 0;
    uint64_t pinned_budget = 0;
    uint64_t ram_budget = 0;
    uint64_t speeds_version = 0;
    uint32_t active_classes_mask = 0;
    uint64_t session_id = 0;
    bool kv_fp8 = true;
    bool kv_draft = false;
    uint8_t force_kv_indexed_mode = 0;  // 0 = auto, 1 = exact, 2 = indexed
    bool prev_kv_indexed = false;
    bool speculation = false;
    bool allow_host_compute = false;
    bool force_host_compute = false;
    bool host_tiers_fixed = false;
    int round_width = 0;
    int expert_group_size = 8;
    uint64_t expert_heat_version = 0;
    uint64_t prev_decode_resident_hash = 0;
    bool operator==(const HomeCacheKey&) const = default;
  };
  struct HomeCacheKeyHash {
    size_t operator()(const HomeCacheKey& k) const noexcept;
  };

  struct WideCacheKey {
    int rows = 0;
    int64_t pos_bucket = 0;
    int64_t max_ctx = 0;
    uint64_t home_hash = 0;
    uint64_t speeds_version = 0;
    uint32_t active_classes_mask = 0;
    bool kv_fp8 = true;
    bool kv_draft = false;
    bool speculation = false;
    int expert_group_size = 8;
    bool operator==(const WideCacheKey&) const = default;
  };
  struct WideCacheKeyHash {
    size_t operator()(const WideCacheKey& k) const noexcept;
  };
  struct WideCacheEntry {
    UnifiedPlan plan;
    PrefillBudgets solved_budgets;
    uint64_t private_ram_bytes = 0;
  };

  std::unordered_map<HomeCacheKey, UnifiedPlan, HomeCacheKeyHash> home_cache_;
  std::unordered_map<WideCacheKey, WideCacheEntry, WideCacheKeyHash> wide_cache_;
  uint64_t home_cache_hits_ = 0;
  uint64_t home_cache_misses_ = 0;
  uint64_t wide_cache_hits_ = 0;
  uint64_t wide_cache_misses_ = 0;
};

}  // namespace flyx::plan
