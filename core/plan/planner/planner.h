// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/plan/planner/placement.h"

namespace flyx::plan {

struct WorkBatch {
  int rows = 1;
  int64_t pos_begin = 0;
  int64_t max_ctx = 0;
  uint64_t session_id = 0;
  int round_width = 0;

  int widest_round_rows = 0;
  bool kv_fp8 = true;
  bool kv_draft = false;
  std::optional<interfaces::KvIndexerSpec> kv_indexer;
  std::optional<bool> force_kv_indexed;
  bool speculation = false;
  bool allow_host_compute = false;
  bool force_host_compute = false;
  int expert_group_size = 8;

  std::optional<PassInputs> passes;

  // Only lowering needs the backend program ABI. A scheduled one-row
  // tail still has the prompt program's checkpoint and output contract.
  interfaces::ManifestPhase manifest_phase() const {
    return rows == 1 && !passes ? interfaces::ManifestPhase::decode : interfaces::ManifestPhase::prefill;
  }

  // Shared by the planner cache and the live launch shortcut. Position
  // is bucketed only for a single unscheduled row.
  uint64_t layout_key() const;
  int64_t post_ctx() const;
  int64_t decode_guard_rows() const;
  int64_t decode_demand_end(int64_t end) const;
  int64_t decode_bucket_end(int64_t end, int64_t capacity) const;
  int64_t decode_replan_at() const;
  int program_rows() const;
};

interfaces::ManifestRequest manifest_request(const WorkBatch&, const Shape&, const interfaces::BoundModelTree*,
                                             int64_t end, bool indexed);

struct ActiveWeightLayout {
  struct Entry {
    uint64_t bytes = 0;

    bool single_copy = false;
    bool operator==(const Entry&) const = default;
  };
  bool operator==(const ActiveWeightLayout&) const = default;
  uint32_t known_classes_mask = 0;
  std::unordered_map<uint64_t, Entry> resident;
};

struct RealProbe {
  Limits budgets;
  uint64_t active_layout_hash = 0;
  int active_phase = -1;
  bool active_kv_indexed = false;
  std::vector<LayerResidency2D> current_layers;
  uint32_t active_classes_mask = ~0u;
  std::optional<VmmCostModel> vmm_cost;
  int max_pass_rows = 16384;
  int min_shape_rows = 512;
  bool allow_layer_by_layer = true;
  bool include_lent_in_arena = true;
  uint64_t held_granule_bytes = 2ull << 20;
  bool host_tiers_fixed = false;

  bool pageable_weights_only = false;
  bool weight_tiers_fixed() const { return host_tiers_fixed || pageable_weights_only; }
  bool pageable_weight(uint64_t key) const {
    return pageable_weights_only || (host_tiers_fixed && fixed_host_pageable_keys.count(key) != 0);
  }

  bool single_copy_experts = false;

  bool decode_streamed_weights = false;

  bool decode_stream_all = false;

  int decode_sessions = 1;

  bool weights_on_disk = false;
  std::unordered_set<uint64_t> fixed_host_pageable_keys;

  std::unordered_set<uint64_t> session_resident_keys;

  std::unordered_set<uint64_t> prev_decode_resident_keys;

  std::optional<Limits> decode_budgets;

  std::shared_ptr<const ActiveWeightLayout> active_weights;

  std::unordered_set<uint64_t> session_pinned_keys;
  std::unordered_set<uint64_t> other_phase_off_gpu_keys;
};

struct Plan {
  bool ok = false;
  std::string error;
  // Borrow a published layout without copying its walk. Clearing or
  // evicting the planner cache also invalidates the execution shortcut.
  std::weak_ptr<const Plan> cached;
  bool cache_hit = false;
  bool kv_indexed = false;
  uint64_t layout_hash = 0;
  int phase = 0;
  Shape shape;
  PassSplit passes;
  std::vector<LayerResidency2D> layers;
  WalkPlan walk_plan;
  WalkResult walk_result;

  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  interfaces::ManifestRequest manifest_req;
  uint32_t walk_arena_mask = 0;
  bool walk_include_lent = false;
  uint64_t walk_granule_bytes = 0;
  uint64_t walk_carried_prefill_bytes = 0;

  PageableStageRounds pageable_stage_rounds;
  std::vector<interfaces::ObjectLocation> object_locations;
  std::unordered_set<uint64_t> resident_keys;
  std::unordered_set<uint64_t> host_read_keys;

  void update_pinned_reads(std::unordered_set<uint64_t>& pinned) const;
  std::unordered_set<uint64_t> host_compute_keys;
  std::unordered_set<uint64_t> off_gpu_keys;
  uint64_t held_peak_bytes = 0;

  uint64_t decode_ring_bytes = 0;
  HandPlan hand_plan;

  MoveInCost move_in;
  double move_in_ms = 0.0;
  double exec_ms = 0.0;
  double move_to_decode_ms = 0.0;
  double total_cost_ms = 0.0;

  bool manual_origin = false;

  size_t solver_walks_evaluated = 0;
  bool solver_budget_exhausted = false;
  bool solver_exact = false;

  int depth_probe_pull = 0;
  int depth_probe_stage = 0;
  size_t depth_probe_walks = 0;
  bool depth_probe_truncated = false;
  bool depth_probe_won = false;
};

using BuildManifestForRequestFn = std::function<interfaces::ResourceManifest(const interfaces::ManifestRequest&)>;
using BudgetForShapeQueryFn = std::function<std::optional<Limits>(const Shape&)>;

struct Amortization {
  int expert_swap_rounds = 64;
  int kv_pin_rounds = 256;
  int kv_switch_rounds = 64;
  bool valid() const { return expert_swap_rounds >= 1 && kv_pin_rounds >= 1 && kv_switch_rounds >= 1; }
  bool operator==(const Amortization&) const = default;
};

struct SearchPolicy {
  std::vector<int> candidate_pull_ahead;
  std::vector<int> candidate_stage_ahead;
  size_t max_walks = 0;
  bool allow_depth_proposal = true;
  bool operator==(const SearchPolicy&) const = default;
};

struct PlanRequest {
  const interfaces::BoundModelTree* bound_model = nullptr;
  RealProbe state;
  const HardwareProbe* speeds = nullptr;
  const ExpertHeatTable* expert_heat = nullptr;
  WorkBatch work;

  std::vector<DenseCpuFit> dense_cpu_fits;
  BuildManifestForRequestFn build_manifest;
  EstimateWorkForStepFn estimate_step_work;

  BudgetForShapeQueryFn budget_for_shape;
  const HandPlan* hand_plan_override = nullptr;
  std::vector<Shape> candidate_shapes;
  std::string model_name;
  Amortization amortization;
  SearchPolicy search;

  std::vector<ShapeCandidateSummary>* evaluated_shapes = nullptr;

  bool reusable_tree_manifest = false;
  bool use_cache = true;
};

uint64_t compute_plan_layout_hash(const interfaces::ResourceManifest& manifest, const WalkPlan& wp, const Shape& shape,
                                  int phase, uint32_t active_classes_mask, bool kv_indexed = false);

struct RebalanceEval {
  int added_experts = 0;
  int evicted_experts = 0;
  uint64_t added_bytes = 0;
  uint64_t evicted_bytes = 0;
  double transfer_ms = 0.0;
  double swap_cost_ms = 0.0;
  double validated_ms = 0.0;
  double saving_per_round_ms = 0.0;
  double cur_hit_rate = 0.0;
  double new_hit_rate = 0.0;
  bool worth_swapping = false;
};

RebalanceEval evaluate_mid_decode_rebalance(const std::vector<LayerResidency2D>& cur_layers, const Plan& cand_plan,
                                            const RouterHits& held_out, const HardwareProbe& speeds,
                                            const std::unordered_set<uint64_t>& pageable_keys, int64_t active_ctx,
                                            const EstimateWorkForStepFn& estimate_step_work, double elapsed_rounds,
                                            double remaining_rounds_cap, double publish_overhead_ms = 0.0,
                                            double previous_savings_ms = 0.0);

uint64_t resident_key_hash(const std::unordered_set<uint64_t>& keys);

class Planner {
 public:
  explicit Planner(Formula formula = {}) : costs(formula) {}
  Plan plan(const PlanRequest&);
  void clear_cache();
  uint64_t decode_layout_cache_hits() const { return hit[1]; }
  uint64_t decode_layout_cache_misses() const { return miss[1]; }
  uint64_t wide_cache_hits() const { return hit[0]; }
  uint64_t wide_cache_misses() const { return miss[0]; }
  uint64_t kv_geometry_resolutions() const { return geometries.resolutions(); }

 private:
  Formula costs;
  KvGeometryInterner geometries;
  struct Entry {
    uint64_t source_key = 0;
    std::shared_ptr<const Plan> result;
    std::shared_ptr<const ActiveWeightLayout> source;
    struct Part {
      Shape shape;
      Limits solved, peak;
    };
    std::vector<Part> parts;
  };
  std::array<std::unordered_map<uint64_t, Entry>, 2> caches;
  std::array<uint64_t, 2> hit{}, miss{};
  uint64_t fingerprint(const PlanRequest&, uint64_t resident);
};
struct LoadReservation {
  uint64_t host_peak_bytes = 0;
  uint64_t stream_arena_bytes = 0;
  uint64_t held_peak_bytes = 0;
};
void set_load_reservation(flyx_res_layout& result, const LoadReservation* hand, uint64_t decode_estimate);

uint64_t pinned_budget_limit(uint64_t available, int64_t explicit_mb);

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
  Limits budgets{};
  bool full_device_kv = false;
  int64_t explicit_pinned_mb = -1;
  uint64_t dual_copy_cap_bytes = 0;
  const interfaces::ResourceManifest* lbl_manifest = nullptr;
  const HandLoadPlacement* hand = nullptr;
};

struct LoadPlacement {
  WalkPlan plan;
  WalkResult walk;
  PoolLayout pool_layout;
  std::unordered_set<uint64_t> pinned;
  std::unordered_set<uint64_t> pageable;
  std::unordered_set<uint64_t> dual_copy_keys;
  std::unordered_set<uint64_t> single_copy_keys;
  bool single_copy_experts = false;
  size_t direct_weights = 0;
  size_t dual_copy_weights = 0;
  size_t spilled = 0;
  std::string error;
};

LoadPlacement plan_load_placement(const LoadPlacementInput& input, const Plan* decode_plan);

void apply_load_ownership(const interfaces::ResourceManifest& manifest,
                          const std::unordered_set<uint64_t>& dual_copy_keys,
                          const std::unordered_set<uint64_t>& single_copy_keys, WalkPlan* walk_plan);

}  // namespace flyx::plan
