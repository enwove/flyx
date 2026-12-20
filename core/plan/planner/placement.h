// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/plan/formula/rates.h"
#include "core/plan/planner/binding.h"

namespace flyx::plan {

enum class ResidencyFailKind : uint8_t { none = 0, vram = 1, pinned = 2, ram = 3, other = 4 };

struct ShapeCandidateSummary {
  Shape shape;
  bool feasible = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;
  double total_ms = 0.0;
  double pass_ms = 0.0;
  double decode_copy_back_ms = 0.0;
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double move_in_ms = 0.0;
  double compute_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double vmm_pass_ms = 0.0;
  uint64_t held_vram_bytes = 0;
  uint64_t resident_weight_bytes = 0;
  int resident_weight_objects = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t private_host_ram_bytes = 0;
  uint64_t h2d_total_bytes = 0;
  uint64_t d2h_total_bytes = 0;
  uint64_t stage_bytes_total = 0;
  int pull_ahead = 1;
  int stage_ahead = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  bool budget_exhausted = false;
};

struct LayerSliceLimits {
  int count = 0;
  int alignment = 1;
};

std::vector<Shape> default_candidate_shapes(int request_rows, int min_rows = 512, int max_sub_rows = 0,
                                            LayerSliceLimits slices = {});

using ManifestBuilderFn = std::function<interfaces::ResourceManifest(const Shape&)>;
using SpeedBuilderFn = std::function<bool(const interfaces::ResourceManifest&, const Shape&, StepCosts*, std::string*)>;
using OtherPhaseMaskFn = std::function<std::vector<uint8_t>(const interfaces::ResourceManifest&)>;
using BudgetForShapeFn = std::function<std::optional<Limits>(const Shape&)>;

class PassPricing;
struct PlanQuote;

struct PlanRequest;
// Legal accesses come from the lowered program. The solver chooses among
// them without guessing which kernel or graph a row count will run.
struct AccessRules {
  static constexpr uint32_t bit(interfaces::ObjectKind k) { return 1u << unsigned(k); }
  uint32_t stream = ~0u;
  uint32_t map = 0;
  uint32_t pageable_map = 0;
  uint32_t host_compute = 0;
  int rows = 0;
  int64_t position = 0;
  int stage_rows = 0;

  bool streams(interfaces::ObjectKind k) const { return stream & bit(k); }
  bool maps(interfaces::ObjectKind k) const { return map & bit(k); }
  bool stages(interfaces::ObjectKind k) const { return pageable_map & bit(k); }
};

AccessRules access_rules(const interfaces::ManifestRequest&, const PlanRequest&);

struct PlacementInput {
  Formula formula;
  std::vector<StepWorkEstimate> work;
  PageableStageRounds stage_rounds;
  const PlanRequest* request = nullptr;
  const HandPlan* manual = nullptr;
  PassWalkContract contract;
  AccessRules access;
  Keep weight_fallback = Keep::streamed;
  bool kv_indexed = false;
  const interfaces::ResourceManifest* manifest = nullptr;
  Shape shape;
  Limits budgets;
  StepCosts speeds;

  std::vector<uint8_t> moves_off_device_in_other_phase;

  std::vector<uint8_t> pinned_in_other_phase;

  std::vector<uint8_t> decode_resident_in_other_phase;

  std::vector<uint8_t> fixed_host_pageable;

  std::vector<uint8_t> must_be_resident;

  std::vector<uint8_t> move_in_source;

  bool price_move_in = false;

  MoveInCost move_in_outside;

  bool single_copy_experts = false;
  uint64_t decode_held_peak_bytes = 0;

  ManifestBuilderFn build_manifest;

  std::function<std::shared_ptr<const interfaces::ResourceManifest>(const Shape&)> shared_manifest;
  SpeedBuilderFn build_speeds;
  OtherPhaseMaskFn build_other_phase_mask;
  OtherPhaseMaskFn build_pinned_in_other_phase_mask;
  OtherPhaseMaskFn build_decode_resident_mask;
  OtherPhaseMaskFn build_fixed_host_pageable_mask;
  OtherPhaseMaskFn build_must_be_resident_mask;
  OtherPhaseMaskFn build_move_in_source_mask;
  std::function<MoveInCost(const interfaces::ResourceManifest&)> build_move_in_outside;
  BudgetForShapeFn budget_for_shape;
  std::vector<Shape> candidate_shapes;
  int min_shape_rows = 512;
  int max_shape_rows = 0;

  bool certify_small_domain = true;

  size_t max_walks = 0;

  std::vector<int> candidate_pull_ahead;
  std::vector<int> candidate_stage_ahead;

  bool optimize_row_result_hold = true;

  std::string plan_name = "solved-prefill";
  std::string model_name;

  uint32_t stream_arena_kind_mask = ~0u;

  bool include_lent_in_arena = false;

  bool pack_resident_weights_in_pool = false;

  bool emit_hand_plan_json = true;

  uint64_t held_granule_bytes = 2ull << 20;

  std::function<std::shared_ptr<const PassPricing>(const Shape&, const interfaces::ResourceManifest&)> build_pricing;
};

struct PlacementResult {
  bool ok = false;
  ResidencyFailKind fail_kind = ResidencyFailKind::none;
  std::string error;

  std::string search_method;

  bool exact = false;

  bool budget_exhausted = false;
  HandPlan hand_plan;
  std::string plan_json;
  WalkPlan walk_plan;
  WalkResult walk_result;
  PassTiming timing;
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_host_ram_bytes = 0;
  uint64_t resident_weight_bytes = 0;
  uint64_t streamed_pinned_weight_bytes = 0;
  uint64_t streamed_pageable_weight_bytes = 0;
  int resident_weight_objects = 0;
  int streamed_pinned_weight_objects = 0;
  int streamed_pageable_weight_objects = 0;
  int held_row_result_objects = 0;
  int spilled_row_result_objects = 0;
  uint64_t row_result_pinned_peak_bytes = 0;
  size_t walks_evaluated = 0;
  std::vector<ShapeCandidateSummary> evaluated_shapes;

  std::shared_ptr<const PlanQuote> pass_quote;
};

PlacementResult choose_placement(const PlacementInput& input);
uint64_t decode_placement_key(const interfaces::ResourceObject& o, std::optional<uint64_t> session);

struct PassPricingInputs {
  const PassSplit* split = nullptr;
  const StepCosts* source_speeds = nullptr;
  PageableStageRounds stage_rounds;
  const ExpertHeatTable* heat = nullptr;
  int launch_rows = 1;

  std::function<std::shared_ptr<const interfaces::ResourceManifest>(const RowPass&)> pass_manifest;
  const HardwareProbe* speeds = nullptr;

  std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step, int rows, int64_t ctx_pos)>
      estimate_step_work;
  PassWalkContract contract;

  BudgetForShapeFn budget_for_shape;
  Limits budgets;
  HostTierFacts facts;

  const std::unordered_set<uint64_t>* decode_resident_keys = nullptr;
  std::optional<uint64_t> decode_placement_session;
  uint64_t decode_held_peak_bytes = 0;

  OtherPhaseMaskFn move_in_source;
  OtherPhaseMaskFn must_be_resident;
  std::function<MoveInCost(const interfaces::ResourceManifest&)> move_in_outside;

  std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry;

  std::shared_ptr<const interfaces::ResourceManifest> source_manifest;
};

double hosted_fetch_ms(double bytes, const HardwareProbe& speeds);

enum class HostedFetchPlacement : uint8_t {
  none,
  steps,
  serial,
};

struct HostedFetchAttribution {
  HostedFetchPlacement placement = HostedFetchPlacement::none;
  uint64_t bytes = 0;
  std::vector<uint64_t> step_bytes;
  int reader_steps = 0;
  int slices = 0;
  std::string serial_reason;
};

int64_t hosted_sparse_prefix(const interfaces::ResourceManifest& m, const interfaces::SessionKvGeometry& g);
HostedFetchAttribution attribute_hosted_fetch(const interfaces::ResourceManifest& m,
                                              const interfaces::SessionKvGeometry* geometry, int64_t pos, int64_t rows);

struct WalkBudget {
  size_t max_walks = 0;
  size_t walks_used = 0;
  bool exhausted = false;
  bool take();
  bool spent() const { return max_walks != 0 && walks_used >= max_walks; }
};

struct PlanQuoteKeys {
  double total_ms = 0.0;
  uint64_t traffic_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
};

bool better_keys(const PlanQuoteKeys& a, const PlanQuoteKeys& b);

PlanQuoteKeys keys_of(const PassTiming& timing, const WalkResult& walk);

struct PassPrice {
  RowPass pass;
  bool fits = false;
  bool priced = false;
  double pass_ms = 0.0;

  double hosted_kv_ms = 0.0;
  uint64_t hosted_bytes = 0;
  HostedFetchPlacement hosted_placement = HostedFetchPlacement::none;
  uint64_t device_need_bytes = 0;
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t traffic_bytes = 0;
};

struct FirstPass {
  RowPass pass;
  std::shared_ptr<const interfaces::ResourceManifest> manifest;
  PassProjection projection;
  WalkResult walk;
  bool reused_walk = false;
};

struct PlanQuote {
  bool valid = false;
  bool feasible = false;
  std::string error;

  ResidencyFailKind fail_kind = ResidencyFailKind::none;

  size_t walks_evaluated = 0;
  bool budget_exhausted = false;
  int fail_pass = -1;
  uint64_t fail_need_bytes = 0;
  uint64_t fail_budget_bytes = 0;

  bool device_fits = true;
  bool pinned_fits = true;
  bool ram_fits = true;

  uint64_t device_need_bytes = 0;
  uint64_t held_vram_bytes = 0;
  uint64_t pinned_peak_bytes = 0;
  uint64_t private_ram_bytes = 0;
  uint64_t pageable_bytes = 0;
  uint64_t stage_ring_bytes = 0;

  uint64_t h2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t stage_bytes = 0;
  uint64_t host_read_bytes = 0;
  double pass_ms = 0.0;
  double hosted_kv_ms = 0.0;
  uint64_t hosted_bytes = 0;
  double hosted_serial_ms = 0.0;
  double compute_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double vmm_pass_ms = 0.0;

  MoveInCost move_in;
  double decode_copy_back_ms = 0.0;
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double home_ms() const { return decode_copy_back_ms + kv_reload_ms + transition_vmm_ms; }

  PlanQuoteKeys keys;
  std::vector<PassPrice> passes;
  std::vector<double> exposed_ms;
  FirstPass first;

  int pull_ahead_limit = 0;
};

using PlanQuoteFn = std::function<std::optional<PlanQuote>(const WalkSource& src, const WalkResult* walked,
                                                           const WalkOptions* walked_with)>;

PlanQuote quote_or_refuse(const PlanQuoteFn& fn, const WalkSource& src, const WalkResult* walked = nullptr,
                          const WalkOptions* walked_with = nullptr);

class PassPricing {
 public:
  explicit PassPricing(const PassPricingInputs& in);
  PassPricing(const PlacementInput& in, const WalkOptions& options);

  bool ok() const { return ok_; }
  const std::string& error() const { return error_; }

  PlanQuote quote(const WalkSource& src, const WalkResult* walked = nullptr, const WalkOptions* walked_with = nullptr,
                  WalkBudget* budget = nullptr, bool retain_first = true) const;

  int max_pull_ahead() const;

  const WalkOptions& walk_options() const { return wopt_; }
  int passes() const { return int(passes_.size()); }
  const RowPass& pass(int k) const { return passes_[size_t(k)].pass; }
  const std::shared_ptr<const interfaces::ResourceManifest>& manifest(int k) const {
    return passes_[size_t(k)].manifest;
  }
  const Limits& budgets(int k) const { return passes_[size_t(k)].budgets; }

 private:
  struct PassFacts {
    RowPass pass;
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
    StepCosts speeds;
    Limits budgets;

    HostedFetchAttribution hosted;
    double hosted_serial_ms = 0.0;
    ProjectionIndexMap from_source;
  };
  void build(const PassPricingInputs& in);
  bool refuse(std::string why);

  bool ok_ = false;
  std::string error_;
  std::vector<PassFacts> passes_;
  std::shared_ptr<const interfaces::ResourceManifest> source_manifest_;
  PageableStageRounds stage_rounds_;
  WalkOptions wopt_;
  HostTierFacts facts_;
  std::vector<uint8_t> decode_resident_;
  uint64_t decode_held_peak_bytes_ = 0;
  bool price_move_in_ = false;
  std::vector<uint8_t> move_in_source_;
  std::vector<uint8_t> must_be_resident_;
  MoveInCost move_in_outside_;
  uint64_t move_in_granule_bytes_ = 0;
};
struct HostTierCandidate {
  int id = -1;
  uint64_t logical_bytes = 0;
  uint64_t aligned_granule_bytes = 0;
  uint64_t access_bytes_per_pass = 0;
  double pinned_benefit_ms = 0.0;
  bool must_be_pinned = false;
  bool startup_critical = false;
  bool needs_ring = false;
  int first_use_step = -1;
  int arena_group = -1;
  int tie_key = 0;
};

struct HostTierRequest {
  size_t num_objects = 0;
  std::vector<HostTierCandidate> candidates;
  uint64_t base_pinned_bytes = 0;
  uint64_t pinned_budget_bytes = 0;
  int pull_ahead = 1;
  uint64_t granule_bytes = 2ull << 20;
  uint64_t locked_max_pageable_piece = 0;
  uint64_t packed_boundary_granules_per_obj = 1;
  std::vector<std::pair<int, uint64_t>> arena_group_max_bytes;
};

struct HostTierResult {
  bool feasible = false;
  bool all_fit_pinned = true;
  uint64_t estimated_ring_bytes = 0;
  uint64_t pinned_assigned_bytes = 0;
  uint64_t pageable_assigned_bytes = 0;
  uint64_t accounted_pinned_bytes = 0;
  size_t spilled_count = 0;
  double total_pinned_benefit_ms = 0;
  std::vector<uint8_t> is_pageable;
};

class HostTierAllocator {
 public:
  static uint64_t round_up_granule(uint64_t bytes, uint64_t granule) noexcept;
  static HostTierResult solve(const HostTierRequest& req);
};
enum class DensePath : uint8_t { host_read = 0, streamed = 1, cpu = 2 };

const char* dense_path_name(DensePath p);

struct DenseCpuFit {
  int physical_layer = -1;
  uint64_t mlp_bytes = 0;
  double mlp_flops_per_row = 0.0;
  int hidden = 0;
  bool executable = false;
  bool bit_exact = false;
};

struct DenseOffloadObject {
  int id = -1;
  uint64_t bytes = 0;
  int visits = 1;
  double flops_per_row = 0.0;
  bool pageable = false;
  DenseCpuFit cpu;
};

struct DenseRates {
  double h2d_bytes_per_ms = 0.0;
  double mapped_bytes_per_ms = 0.0;
  double stage_bytes_per_ms = 0.0;
  double hbm_bytes_per_ms = 0.0;
  static DenseRates of(const HardwareProbe& speeds);
};

struct DensePathPrice {
  double gpu_ms = 0.0;
  double host_read_ms = 0.0;
  double cpu_ms = 0.0;
  double dma_ms = 0.0;
  double stage_ms = 0.0;
  double streamed_ms() const { return std::max({dma_ms, stage_ms, gpu_ms}); }
};
DensePathPrice price_dense_paths(const DenseOffloadObject& o, int rows, const HardwareProbe& speeds,
                                 const DenseRates& rates);

bool dense_cpu_allowed(const DenseOffloadObject& o, const HardwareProbe& speeds, bool allow_auto, bool force);

struct DenseRoundLanes {
  std::vector<double> serial_ms;
  std::vector<double> dma_ms;
  std::vector<double> stage_ms;
  double first_dma_ms = 0.0;
};
double dense_round_ms(const DenseRoundLanes& lanes);

double dense_round_exposed_ms(const DenseRoundLanes& lanes);

struct DenseChoiceRequest {
  std::vector<DenseOffloadObject> objects;
  int rows = 1;

  int decode_sessions = 1;

  double base_serial_ms = 0.0;
  std::optional<double> batch_base_ms;
  bool streaming_allowed = false;
  bool arena_held = false;

  double arena_cost_ms = 0.0;
  bool allow_auto_cpu = false;
  bool force_cpu = false;
  bool force_streamed = false;
};

struct DenseChoice {
  std::vector<DensePath> path;
  double round_ms = 0.0;
  double host_read_round_ms = 0.0;
  bool any_streamed = false;
  bool any_cpu = false;
};

DenseChoice choose_dense_paths(const DenseChoiceRequest& req, const HardwareProbe& speeds);
struct MoeLayerCurveInput {
  int physical_layer = -1;
  int visits = 1;
  int top_k = 1;
  int hidden = 0;
  double flops_per_route = 0.0;
  bool allow_cpu_compute = false;
  bool force_cpu_compute = false;

  std::vector<int> object_ids;
  std::vector<uint64_t> object_bytes;
  std::vector<double> object_prob;
  std::vector<int> object_expert_count;
};

struct KnapsackChoice {
  int prefix_count = 0;
  uint64_t bytes = 0;
  double gain_ms = 0.0;
};

struct KnapsackGroup {
  int tag = -1;
  bool is_moe = false;
  std::vector<int> object_ids;
  std::vector<uint64_t> object_bytes;
  std::vector<double> full_gain_curve;
  std::vector<KnapsackChoice> choices;
};

struct SteadyKnapsackResult {
  bool ok = false;
  uint64_t capacity_bytes = 0;
  uint64_t step_bytes = 1;
  int buckets = 0;
  double total_gain_ms = 0.0;
  std::vector<int> chosen_prefix;
  std::vector<double> dp_curve_ms;

  double gain_at_bytes(uint64_t vram_bytes) const;

  double shadow_price_ms_per_byte(uint64_t delta_bytes) const;
};

std::vector<double> compute_moe_expected_latency_curve(const MoeLayerCurveInput& layer, int decode_rows,
                                                       const HardwareProbe& speeds);

KnapsackGroup build_moe_knapsack_group(const MoeLayerCurveInput& layer, int decode_rows, const HardwareProbe& speeds,
                                       int max_choices = 36);

KnapsackGroup build_binary_knapsack_group(int tag, std::vector<int> object_ids, std::vector<uint64_t> object_bytes,
                                          double gain_ms);

SteadyKnapsackResult solve_steady_knapsack_dp(const std::vector<KnapsackGroup>& groups, uint64_t capacity_bytes,
                                              int max_buckets = 512);

}  // namespace flyx::plan
