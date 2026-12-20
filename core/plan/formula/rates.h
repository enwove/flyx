// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <deque>

#include "core/interfaces/hardware_metrics.h"
#include "core/interfaces/layer_work.h"
#include "core/interfaces/model.h"
#include "core/interfaces/model_tree.h"
#include "core/plan/formula/footprint.h"
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <unordered_set>

namespace flyx::plan {

// Compare all legal layouts on the same time scale. The cost of moving to
// the layout can be amortized over repeated executions.
struct Formula {
  double graph_ms = 0.0;
  double search_ms = 0.0;
  double movement_weight = 1.0;

  double total_ms(double execution, double movement, size_t passes = 1) const {
    return execution + movement_weight * movement + graph_ms * passes + search_ms;
  }
};

struct LayerResidency2D {
  int physical_layer = -1;
  bool dense_on_device = true;
  int resident_experts = 0;
  int total_experts = 0;
  bool cold_on_cpu = false;
  std::vector<int> resident_expert_ids;
  std::vector<int> host_expert_ids;
};

struct StepCosts {
  struct ExpertRead {
    int object;
    double bytes;
  };
  struct Accesses {
    double cpu_start_ms = 0;
    double kv_bytes = 0;
    std::vector<ExpertRead> experts;
  };
  std::vector<Accesses> accesses;
  double cpu_bytes_per_ms = 0;
  std::vector<double> step_compute_ms;
  double pcie_h2d_bytes_per_ms = 0.0;
  double pcie_d2h_bytes_per_ms = 0.0;
  double stage_bytes_per_ms = 0.0;
  double decode_pageable_copy_bytes_per_ms = 0.0;

  double host_ddr_bytes_per_ms = 0.0;

  double pcie_mapped_bytes_per_ms = 0.0;
  std::optional<VmmCostModel> vmm;
  double host_pin_alloc_bytes_per_ms = 0.0;

  struct StepParts {
    double priced_ms = 0.0;
    double hbm_bytes_per_ms = 0.0;
    double attn_compute_ms = 0.0;
    double kv_bytes = 0.0;
    double gemm_compute_ms = 0.0;
    double weight_bytes = 0.0;
    double act_bytes = 0.0;
    bool has_cpu_cold = false;
    double cpu_cold_ms = 0.0;
    double floor_ms = 0.0;
    double price_ms(double weight_credit_bytes, double kv_credit_bytes) const;
  };

  struct HbmCredit {
    int object = -1;
    bool kv = false;
    double credit_bytes = 0.0;
    uint64_t mapped_bytes = 0;
  };
  std::vector<StepParts> step_parts;
  std::vector<HbmCredit> hbm_credits;
  std::vector<uint32_t> hbm_credit_begin;

  int hbm_unattributed_steps = 0;

  std::vector<uint64_t> hosted_read_bytes;

  double hosted_read_bytes_per_ms = 0.0;
};

struct StepTiming {
  int step_index = 0;
  double compute_ms = 0.0;
  double h2d_ms = 0.0;
  double d2h_ms = 0.0;
  double stage_ms = 0.0;
  double vmm_ms = 0.0;
  double exposed_transfer_ms = 0.0;
  double step_ms = 0.0;
  double comp_start_ms = 0.0;
  double comp_end_ms = 0.0;
  double pull_start_ms = 0.0;
  double pull_end_ms = 0.0;
  double stage_start_ms = 0.0;
  double stage_end_ms = 0.0;
  double wb_end_ms = 0.0;
  double hosted_read_ms = 0.0;
};

inline constexpr uint8_t kMoveInNoDeviceCopy = 0;
inline constexpr uint8_t kMoveInDeviceCopy = 1;
inline constexpr uint8_t kMoveInDeviceOnly = 2;
inline constexpr uint8_t kMoveInUnknown = 3;
inline constexpr uint8_t kMoveInUnpriced = 4;
inline constexpr uint8_t kMoveInDisk = 5;

struct MoveInCost {
  uint64_t h2d_pinned_bytes = 0;
  uint64_t h2d_pageable_bytes = 0;
  uint64_t d2h_bytes = 0;

  uint64_t d2h_pageable_bytes = 0;
  uint64_t stage_ring_alloc_bytes = 0;

  uint64_t leave_bytes = 0;
  uint64_t map_granules = 0;
  uint64_t unmap_granules = 0;
  uint64_t unknown_bytes = 0;
  int entered_objects = 0;
  int left_objects = 0;

  bool estimated = false;
  double ms = 0.0;
};

struct PassTiming {
  double expert_bytes = 0, cold_expert_bytes = 0, kv_read_bytes = 0, cold_ms = 0;
  bool valid = false;
  std::string error;
  double total_ms = 0.0;
  double compute_total_ms = 0.0;
  double exposed_transfer_total_ms = 0.0;
  double startup_stall_ms = 0.0;
  double h2d_total_ms = 0.0;
  double d2h_total_ms = 0.0;
  double stage_total_ms = 0.0;
  double vmm_pass_total_ms = 0.0;
  double vmm_publish_ms = 0.0;
  double pass_ms = 0.0;
  double decode_copy_back_ms = 0.0;
  double kv_reload_ms = 0.0;
  double transition_vmm_ms = 0.0;
  double ttft_ms = 0.0;
  uint64_t decode_only_weight_bytes = 0;
  uint64_t tail_overlapped_decode_bytes = 0;
  uint64_t non_overlappable_pinned_bytes = 0;
  uint64_t non_overlappable_pageable_bytes = 0;
  uint64_t kv_reload_bytes = 0;
  uint64_t stage_bytes_total = 0;

  uint64_t hosted_read_bytes_total = 0;
  double hosted_read_total_ms = 0.0;
  std::vector<StepTiming> steps;

  MoveInCost move_in;
};

struct DecodeTransitionContext {
  std::span<const uint8_t> decode_resident_in_other_phase;
  uint64_t decode_held_peak_bytes = 0;
  uint64_t held_granule_bytes = 2ull << 20;
};

PassTiming price_walk_pass(const interfaces::ResourceManifest& manifest, const WalkPlan& plan,
                           const WalkResult& walk_result, const StepCosts& speeds,
                           const DecodeTransitionContext* transition = nullptr);

struct DeeperDepthProposal {
  int pull_ahead = 1;
  int stage_ahead = 0;
  double replay_ms = 0.0;
  double source_replay_ms = 0.0;
};
std::optional<DeeperDepthProposal> propose_deeper_depth(const interfaces::ResourceManifest& manifest,
                                                        const WalkPlan& plan, const WalkResult& walk,
                                                        const StepCosts& speeds, int pull_limit);

class HardwareProbe;

uint64_t move_in_granule_bytes(const std::optional<VmmCostModel>& vmm, uint64_t held_granule_bytes);

MoveInCost count_move_in(const interfaces::ResourceManifest& m, const WalkPlan& wp, const std::vector<uint8_t>& source,
                         const std::vector<uint8_t>& must_be_resident, const MoveInCost& outside,
                         uint64_t granule_bytes, bool packed);

double price_move_in_ms(const MoveInCost& cost, const HardwareProbe& speeds);
double price_move_in_ms(const MoveInCost& cost, const StepCosts& speeds);

struct ComputeAnchor {
  int rows = 1;
  double flops_per_ms = 0.0;
};

struct StepWorkEstimate {
  double compute_flops = 0.0;
  double weight_read_bytes = 0.0;
  double kv_read_bytes = 0.0;
  double act_bytes = 0.0;
  double attn_flops = 0.0;
  double cold_weight_bytes = 0.0;
  double cold_flops = 0.0;
  double row_handoff_bytes = 0.0;
  int launch_count = 1;

  double moe_flops_per_route = 0.0;
  double moe_expert_bytes_one = 0.0;
  int moe_hidden = 0;
  int moe_top_k = 0;
  int moe_n_experts = 0;

  std::vector<double> use_read_bytes;
};

enum class ColdStrategy : uint8_t {
  gpu_mapped = 0,
  gpu_gather = 1,
  cpu_overlap = 2,
  hybrid_split = 3,
};

struct ColdMoeCost {
  ColdStrategy best = ColdStrategy::gpu_mapped;
  double best_ms = 0.0;
  double gpu_mapped_ms = 0.0;
  double gpu_gather_ms = 0.0;
  double cpu_overlap_ms = 0.0;
  double hybrid_split_ms = 0.0;
};

struct TransitionBytes {
  uint64_t h2d_pinned_bytes = 0;
  uint64_t h2d_pageable_bytes = 0;
  uint64_t kv_reload_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t d2h_pageable_bytes = 0;
  uint64_t vmm_granules = 0;
  uint64_t stage_ring_alloc_bytes = 0;
};

struct TransitionTiming {
  double decode_copy_back_ms = 0.0;
  double kv_reload_ms = 0.0;
  double d2h_ms = 0.0;
  double vmm_ms = 0.0;
  double stage_ring_alloc_ms = 0.0;

  double total_ms = 0.0;
};

struct ExecutionMetrics {
  int rows = 0;
  int64_t ctx_pos = 0;
  bool is_decode_round = false;
  int step_count = 0;

  bool compute_events = false;
  bool host_in_kernels = false;
  double total_flops = 0.0;
  double attn_flops = 0.0;
  double held_hbm_bytes = 0.0;
  int tail_rows = 0;
  double tail_flops = 0.0;
  double compute_ms = 0.0;

  double total_weight_bytes = 0.0;

  uint64_t h2d_bytes = 0;
  double h2d_ms = 0.0;
  uint64_t d2h_bytes = 0;
  double d2h_ms = 0.0;
  uint64_t stage_bytes = 0;
  double stage_ms = 0.0;
  bool stage_exclusive = false;

  bool cpu_in_kernels = false;
  double host_read_bytes = 0.0;

  bool decode_features = false;
  double hbm_bytes = 0.0;
  double cpu_cold_bytes = 0.0;

  double predicted_ms = 0.0;
  double actual_ms = 0.0;
};

enum class ParamProvenance : uint8_t { kPrior = 0, kProbe = 1, kObserved = 2 };

enum class SpeedParam : uint8_t { hbm = 0, pcie_h2d, pcie_d2h, host_read, stage, cpu_cold, gpu_compute, count };
inline constexpr size_t kSpeedParamCount = size_t(SpeedParam::count);

struct ParamEstimate {
  double value = 0.0;
  ParamProvenance source = ParamProvenance::kPrior;
  uint64_t samples = 0;
};

struct ParamSnapshot {
  uint64_t version = 0;
  std::array<ParamEstimate, kSpeedParamCount> params{};
  const ParamEstimate& operator[](SpeedParam p) const { return params[size_t(p)]; }
  const ParamEstimate& hbm() const { return (*this)[SpeedParam::hbm]; }
  const ParamEstimate& pcie_h2d() const { return (*this)[SpeedParam::pcie_h2d]; }
  const ParamEstimate& pcie_d2h() const { return (*this)[SpeedParam::pcie_d2h]; }
  const ParamEstimate& host_read() const { return (*this)[SpeedParam::host_read]; }
  const ParamEstimate& stage() const { return (*this)[SpeedParam::stage]; }
  const ParamEstimate& cpu_cold() const { return (*this)[SpeedParam::cpu_cold]; }
  const ParamEstimate& gpu_compute() const { return (*this)[SpeedParam::gpu_compute]; }
};

class PredictionReconciler {
 public:
  static constexpr double kAlpha = 0.1;
  static constexpr uint64_t kMinSamples = 8;
  static constexpr double kDriftRelError = 0.25;

  bool observe(double predicted_ms, double actual_ms);
  double ewma_rel_error() const;
  uint64_t reconciled_count() const { return reconciled_; }
  uint64_t samples_since_reset() const { return since_reset_; }
  bool drift_detected() const;

  void reset() {
    ewma_log_ratio_ = 0.0;
    since_reset_ = 0;
  }

 private:
  double ewma_log_ratio_ = 0.0;
  uint64_t since_reset_ = 0;
  uint64_t reconciled_ = 0;
};

class DecodeRoundRegression {
 public:
  static constexpr int kRates = 3;
  static constexpr int kTerms = kRates + 1;
  static constexpr double kWindow = 256.0;
  static constexpr double kRidgeWeight = 1.0e-3;
  static constexpr double kMinSamples = 8.0;
  static constexpr double kMinPartialCv = 0.05;
  static constexpr double kHuberRel = 0.5;

  struct Fit {
    std::array<double, kRates> rate_bytes_per_ms{};
    std::array<bool, kRates> identified{};
    std::array<double, kRates> partial_cv{};
    double intercept_ms = 0.0;
    double n_eff = 0.0;
  };

  Fit observe(const std::array<double, kRates>& bytes, double ms, const std::array<double, kRates>& prior_rates);
  Fit fit(const std::array<double, kRates>& prior_rates) const;
  double n_eff() const { return n_eff_; }
  void reset() { *this = DecodeRoundRegression{}; }

 private:
  std::array<std::array<double, kTerms>, kTerms> sxx_{};
  std::array<double, kTerms> sxy_{};
  double n_eff_ = 0.0;
};

class HardwareProbe final {
 public:
  double pcie_h2d_bytes_per_ms = 0.0;
  double pcie_d2h_bytes_per_ms = 0.0;
  double stage_bytes_per_ms = 0.0;
  double decode_copy_bytes_per_ms = 0.0;
  double host_read_bytes_per_ms = 0.0;
  double pcie_mapped_bytes_per_ms = 0.0;
  double cpu_cold_bytes_per_ms = 0.0;
  double cpu_cold_flops_per_ms = 0.0;
  double cpu_wake_ms = 0.045;
  int cold_worker_threads = 0;
  double gather_overhead_ms = 0.0;
  double gather_save_per_cold_ms = 0.0;

  double host_pin_alloc_bytes_per_ms = 0.0;
  std::vector<interfaces::DdrContentionPoint> ddr_contention_curve;

  double gpu_hbm_bytes_per_ms = 0.0;
  double gpu_compute_flops_per_ms = 0.0;
  double gpu_attn_flops_per_ms = 0.0;
  double gpu_launch_overhead_ms = 0.015;
  double kv_index_scan_overhead_ms = 0.05;
  std::vector<ComputeAnchor> gemm_anchors;

  std::optional<VmmCostModel> vmm;

  bool is_cpu_backend = false;

  bool cpu_cold_bit_exact_with_gpu = false;

  std::vector<uint32_t> cold_layer_caps;

  bool cold_cpu_executable(int physical_layer) const;

  bool cold_cpu_auto_eligible(int physical_layer) const;

  uint64_t version = 1;
  uint64_t price_revision = 0;
  uint64_t online_samples = 0;
  uint64_t online_wide_samples = 0;

  double version_anchor_h2d = 0.0;
  double version_anchor_d2h = 0.0;
  double version_anchor_stage = 0.0;
  double version_anchor_hbm = 0.0;
  double version_anchor_compute = 0.0;
  std::vector<ComputeAnchor> version_anchor_gemm;

  double fitted_host_read_bytes_per_ms = 0.0;
  double fitted_cpu_cold_bytes_per_ms = 0.0;

  struct ParamStamp {
    ParamProvenance source = ParamProvenance::kPrior;
    uint64_t samples = 0;
    double anchor = 0.0;
  };
  static constexpr double kObservedFloor = 0.25;
  static constexpr double kObservedCeil = 4.0;
  std::array<ParamStamp, kSpeedParamCount> param_stamps{};
  uint64_t param_version = 0;

  double param_value(SpeedParam p) const;
  double param_estimate(SpeedParam p) const;

  double param_anchor(SpeedParam p) const;

  void stamp_probe(SpeedParam p);

  void stamp_prior(SpeedParam p);

  void stamp_observed(SpeedParam p);
  ParamSnapshot snapshot() const;

  PredictionReconciler decode_reconciler;
  PredictionReconciler prefill_reconciler;
  bool drift_detected() const { return decode_reconciler.drift_detected() || prefill_reconciler.drift_detected(); }

  DecodeRoundRegression decode_regression;
  uint64_t decode_regression_samples = 0;

  bool valid() const {
    return pcie_h2d_bytes_per_ms > 0.0 && gpu_hbm_bytes_per_ms > 0.0 && gpu_compute_flops_per_ms > 0.0;
  }

  static HardwareProbe conservative_defaults();

  double effective_host_ddr_bytes_per_ms() const;

  double query_metric(interfaces::MetricId id) const;

  double effective_flops_per_ms(int rows) const;

  double price_step_compute_ms(const StepWorkEstimate& work, int rows) const;

  StepCosts::StepParts step_compute_parts(const StepWorkEstimate& work, int rows) const;

  double mapped_read_bytes_per_ms() const;

  double price_host_read_ms(uint64_t read_in_place_bytes) const;

  static double expected_split_ms(const flyx_cold_split& p, int rows, int top_k, double mean, double routes,
                                  double hot_ms);
  flyx_cold_split cold_split_costs(double expert_bytes, double route_flops, int hidden) const;
  double price_host_compute_ms(uint64_t cold_weight_bytes, uint64_t row_handoff_bytes, double cold_flops = 0.0) const;

  ColdMoeCost price_cold_moe_ms(int rows, double hot_gpu_ms, double cold_distinct_bytes, double cold_flops,
                                double expected_cold_experts, uint64_t row_handoff_bytes, bool allow_cpu_compute,
                                bool force_cpu_compute = false) const;

  TransitionTiming price_transition_components(const TransitionBytes& tr) const;
  double price_transition_ms(const TransitionBytes& tr) const;
  double pcie_transfer_ms(uint64_t bytes, bool host_to_device, bool pinned) const;

  bool ingest(const ExecutionMetrics& m, bool allow_version_bump = true);

  bool commit_version_if_drifted();
};

class SpeedFeedbackQueue {
 public:
  explicit SpeedFeedbackQueue(size_t capacity = 1024) : capacity_(capacity > 0 ? capacity : 1) {}

  bool push(const ExecutionMetrics& m);

  size_t drain_into(HardwareProbe* speeds, size_t max_items = SIZE_MAX, bool allow_version_bump = true);
  size_t pending() const;
  uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }

  bool claim_decode_sample(uint64_t interval, bool eligible);
  uint64_t decode_rounds() const { return decode_rounds_.load(std::memory_order_relaxed); }

 private:
  size_t capacity_;
  mutable std::mutex mu_;
  std::deque<ExecutionMetrics> q_;
  std::atomic<uint64_t> dropped_{0};
  std::atomic<uint64_t> decode_rounds_{0};
  std::atomic<uint64_t> next_decode_sample_{0};
};

StepWorkEstimate estimate_manifest_step_work(const interfaces::ResourceManifest& manifest, int step_index,
                                             int64_t ctx_pos);

int64_t step_pricing_position(const interfaces::ResourceStep& st, int64_t fallback);

bool step_prices_as_prefill(const interfaces::ResourceStep& st, int rows);

using StepWorkEstimateFn = std::function<StepWorkEstimate(int step_index, int rows, int64_t ctx_pos)>;

class ExpertHeatTable;
bool build_step_speeds_from_hardware(const interfaces::ResourceManifest& manifest, const HardwareProbe& speeds,
                                     const StepWorkEstimateFn& work_fn, StepCosts* out, std::string* err = nullptr,
                                     const ExpertHeatTable* heat = nullptr, int launch_rows = 0);
using RouterHits = std::map<int, std::vector<uint64_t>>;

class ExpertHeatTable {
 public:
  struct LayerStats {
    int n_experts = 0;
    bool has_prior = false;
    bool empirical_prior = false;
    double prompt_mix = 0.0;
    double active_decode_weight = 0.0;
    uint64_t prompt_hits = 0;
    uint64_t decode_hits = 0;
  };

  void seed_from_model_tree(const interfaces::ModuleNode& root);

  void seed_from_manifest(const interfaces::ResourceManifest& manifest);

  void set_layer_prior(int phys_layer, std::span<const double> prior_weights, bool empirical_decode = false);

  bool observe_prompt(int phys_layer, std::span<const uint64_t> counts);

  bool observe_active_decode(int phys_layer, std::span<const uint64_t> delta_counts);

  bool observe_decode(int phys_layer, std::span<const uint64_t> counts);

  void clear_active_decode();

  bool has_active_decode(int phys_layer) const;

  void clear();

  double heat_share(int phys_layer, int expert_first, int expert_count, int fallback_total_experts = 0) const;

  double expert_share(int phys_layer, int expert_id, int fallback_total_experts = 0) const;

  bool has_signal(int phys_layer) const;
  bool has_any_signal() const { return any_signal_; }
  uint64_t version() const { return version_; }
  LayerStats layer_stats(int phys_layer) const;

  static double active_decode_weight(std::span<const uint64_t> counts, std::span<const double> base_p);

  static double fit_mixture(std::span<const uint64_t> counts, std::span<const double> prompt_p,
                            std::span<const double> base_p);

 private:
  struct LayerState {
    int n_experts = 0;
    bool has_prior = false;
    bool empirical_prior = false;
    std::vector<double> prior;
    std::vector<double> decode_ema;
    std::vector<double> base_share;
    std::vector<double> last_prompt_share;
    std::vector<uint64_t> active_decode_counts;
    std::vector<double> blended_share;
    double prompt_mix = 0.0;
    double prompt_mix_obs = 0.0;
    double active_weight = 0.0;
    uint64_t prompt_hits = 0;
    uint64_t active_decode_hits = 0;
    uint64_t decode_hits = 0;
  };

  LayerState& ensure_layer(int phys_layer, int n_experts);
  void recompute_base(LayerState& ls);
  double recompute_blended(LayerState& ls);
  void seed_priors(const std::map<int, std::vector<double>>& priors);
  void walk_tree(const interfaces::ModuleNode& node, std::map<int, std::vector<double>>* priors_by_layer);

  std::map<int, LayerState> layers_;
  bool any_signal_ = false;
  uint64_t version_ = 0;
};
using EstimateWorkForStepFn =
    std::function<StepWorkEstimate(const interfaces::ResourceManifest&, int step_idx, int rows, int64_t ctx_pos)>;
class ExpertHeatTable;

struct DecodeRoundReads {
  double hbm_bytes = 0.0;
  double host_read_bytes = 0.0;

  double cpu_cold_bytes = 0.0;
};

struct LayerStepGeometry {
  int physical_layer = -1;
  double dense_weight_bytes = 0.0;
  double dense_flops_per_row = 0.0;
  int dense_launches = 0;

  bool has_attn = false;
  int n_heads = 0;
  int n_kv = 0;
  int head_dim = 0;
  int sliding_window = 0;
  double kv_bytes_per_token = 0.0;

  interfaces::KvIndexerSpec native_indexer;

  bool has_moe = false;
  int moe_hidden = 0;
  int moe_inter = 0;
  int moe_n_experts = 0;
  int moe_top_k = 0;
  double moe_total_weight_bytes = 0.0;
  double moe_one_expert_bytes = 0.0;
  double moe_flops_per_route = 0.0;
  double moe_router_and_shared_bytes = 0.0;
  double moe_router_and_shared_flops_per_row = 0.0;
};

struct RowPassWork {
  double gemm_flops = 0.0;
  double attn_flops = 0.0;
  int tail_rows = 0;
  double tail_gemm_flops = 0.0;
  double head_flops = 0.0;
  double held_bytes = 0.0;
};

class ExactStepWorkModel : public std::enable_shared_from_this<ExactStepWorkModel> {
 public:
  static std::shared_ptr<ExactStepWorkModel> from_desc(const flyx_model_desc& desc,
                                                       std::span<const flyx_node> prefill_program, bool kv_fp8 = false);
  static std::shared_ptr<ExactStepWorkModel> from_model(const interfaces::Model& model, bool kv_fp8 = false);

  bool valid() const { return !visits_.empty() || head_bytes_ > 0.0 || embed_bytes_ > 0.0; }
  int visit_count() const { return int(visits_.size()); }
  const std::vector<LayerStepGeometry>& visits() const { return visits_; }

  StepWorkEstimate estimate_step(const interfaces::ResourceManifest& manifest, int step_index, int rows,
                                 int64_t ctx_pos) const;

  void model_summary(double* out_active_decode_bytes, double* out_flops_per_row,
                     uint64_t* out_total_weight_bytes = nullptr) const;

  double prefill_pass_flops(int rows, int64_t pos_begin) const;

  RowPassWork prefill_pass_work(int rows, int64_t pos_begin, int slice_rows) const;

  double active_decode_weight_bytes(int rows) const;

  double decode_kv_read_bytes(int64_t ctx_pos) const;

  DecodeRoundReads decode_round_reads(int rows, int64_t ctx_pos, std::span<const LayerResidency2D> layers,
                                      const ExpertHeatTable* heat, int64_t kv_device_positions) const;

  EstimateWorkForStepFn make_planner_callback() const;

 private:
  int hidden_ = 0;
  double embed_bytes_ = 0.0;
  int head_hidden_ = 0;
  int head_vocab_out_ = 0;
  double head_bytes_ = 0.0;
  uint64_t total_unique_weight_bytes_ = 0;
  std::vector<LayerStepGeometry> visits_;
  std::vector<int> phys_to_visit_;
};
inline constexpr double kKvHostGatherCallbackMs = 0.005;
inline constexpr double kExpertPageableLaunchMs = 0.015;

struct RowCostInput {
  const interfaces::ResourceManifest* manifest = nullptr;

  const WalkPlan* walk = nullptr;
  const std::vector<interfaces::ObjectLocation>* locations = nullptr;
  EstimateWorkForStepFn estimate;
  const ExpertHeatTable* heat = nullptr;
  const HardwareProbe* speeds = nullptr;
};

struct RowCost {
  double ms = 0.0;
  double cold_ms = 0.0;
  double expert_bytes = 0.0;
  double cold_expert_bytes = 0.0;
  double kv_read_bytes = 0.0;
  bool ok = false;
};

RowCost price_rows(const RowCostInput& model, int rows, int64_t ctx);

}  // namespace flyx::plan
