// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pass pricer (2D offload): one pass's price from measurement only. Section 4
// of docs/design/offload-plan.md: layer_work + stage_schedule + L1 bounds.
// Section 13 seam: one small interface, exactly one implementation today,
// dedicated unit tests in tests/core/plan/pass_pricer_test.cpp. A second
// implementation (direct whole-pass measurements, another model) replaces it
// here; the table builder does not care. Pure plain data in and out: the model
// arrives as an injected callback (core never includes models/), no backend
// calls, no clocks.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/expert_touch.h"
#include "core/plan/offload_plan.h"
#include "core/plan/refine_fetch.h"
#include "core/plan/split_passes.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

struct PlanTrafficOverlay;
class PassPricer;

// Plain-data breakpoint summary extracted by PassPricer for PlanTable::build
// (keeps PlanTable from reaching into TimeSource internals).
struct SeriesBreakpoint {
  bool is_rows = true;  // true: rows-varying; false: context_length-varying
  int fixed_rows = 0;
  int fixed_context_pos = 0;
  bool rows_interpolable = false;
  std::vector<int> rows;
  std::vector<int> context_lengths;
};

// Plain-data series trace extracted by PassPricer when plan trace is ON.
struct SeriesTraceEntry {
  std::string scope;
  std::string axis;
  struct Point {
    double work = 0;
    double min_ms = 0;
    double max_ms = 0;
    int sample_count = 0;
    int sm_clock_mhz = -1;
    bool operator==(const Point&) const = default;
  };
  std::vector<Point> points;
  bool operator==(const SeriesTraceEntry&) const = default;
};

// One pass's price: milliseconds or the exact missing scopes. proven=false
// (an estimate anywhere, or a single-sample price) never authorizes execution.
struct PricedTime {
  bool ok = false;
  double ms = 0;
  double noise_ms = 0;  // sum of min-max spreads of measured points read (Section 5 & 11b)
  std::string missing;  // exact missing scope(s) (ok=false)
  bool proven = false;  // every stage bound by measurement/proven bound, routing bound-or-measured
  bool operator==(const PricedTime&) const = default;
};

// One layer's work for an execution shape: injected by core/exec (the model's
// real per-layer descriptor) or by tests (fixed LayerDims).
using LayerWorkFn =
    std::function<std::optional<interfaces::LayerWork>(int layer, const interfaces::LayerWorkInput&)>;

// Zero-allocation in-place variant: populates `out` reusing `out`'s and
// `stage_pool`'s capacities. Returns true on success (with out.valid checked).
using LayerWorkIntoFn = std::function<bool(int layer, const interfaces::LayerWorkInput&, interfaces::LayerWork& out,
                                           std::vector<interfaces::WorkStage>* stage_pool)>;

// Model branch-point callback (section 5): reports rows and context positions
// where any stage's KernelScope changes for one layer under `placement`.
using LayerWorkBranchPointsFn = std::function<interfaces::LayerWorkBranchPoints(
    int layer, const interfaces::LayerPlacementInput& placement, int rows_max, int64_t ctx_max)>;

// Pre-resolved measurement bucket handle + stage matcher for one LayerClassGroup
// (resolved once at PlanPrices::build so plain prefill skips hashing/scans).
struct CachedStageBucket {
  int32_t bucket_index = -1;
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string kernel;
  interfaces::LayerDims dims;
};

struct LayerClassGroup {
  int representative_layer = 0;
  int layer_count = 0;
  int experts = 0;
  int top_k = 0;
  bool ctx_invariant = false;
  bool ctx_attn_affine_only = false;
  int attn_dev_kv_positions = 0;
  std::vector<CachedStageBucket> resolved_buckets;

  int32_t find_bucket_index(const interfaces::WorkStage& st) const noexcept {
    for (const auto& rb : resolved_buckets) {
      if (rb.device == st.device && rb.precision == st.precision && rb.kernel == st.kernel &&
          rb.dims == st.dims) {
        return rb.bucket_index;
      }
    }
    return -1;
  }
};

struct CachedProgramLayout {
  bool valid = false;
  bool has_any_measured_blocks = false;
  int n_layers = 0;
  std::vector<int> layer_to_class;
  std::vector<LayerClassGroup> classes;
};

// Reusable caller-owned scratch for zero-allocation PassPricer::passes_time
// (embedded in PickScratch and pre-reserved by PlanTable::init_scratch).
// Multi-pass launches wider than kMaxWindowPasses stream through 1 pass buffer
// so build and lookup scratch stay O(n_layers) regardless of rows_max / width.
struct PassPricerScratch {
  static constexpr size_t kMaxWindowPasses = 16;

  std::vector<std::vector<interfaces::LayerWork>> per_pass_work;
  std::vector<interfaces::WorkStage> stage_pool;
  std::vector<ChunkView> chunks;
  interfaces::ExpertRowCounts routing;
  std::vector<interfaces::LayerWorkInput::ScalarExpertSummary> scalar_routing;
  interfaces::LayerWorkInput work_input;
  std::vector<interfaces::LayerPlacementInput> local_inputs;  // used only when caller passes empty precomputed_inputs
  std::vector<interfaces::LayerWork> class_work_scratch;
  std::vector<double> class_ms_scratch;
  std::vector<double> class_noise_scratch;
  static constexpr size_t kMaxInvSlots = 32;
  struct InvariantAttnTerm {
    size_t class_idx = 0;
    int layer_count = 0;
    int dev_kv_positions = 0;
    int sliding_window = 0;
    double flops_per_pair = 0.0;
    int32_t bucket_index = -1;
    interfaces::WorkStage tmpl_stage;
  };
  struct CtxInvariantSlot {
    const CachedProgramLayout* layout = nullptr;
    const PassPricer* pricer = nullptr;
    int rows = -1;
    int rows_per_pass = -1;
    WorkPhase phase = WorkPhase::prefill;
    bool emit_head = true;
    bool all_logits = false;
    bool valid = false;
    bool all_classes_cached = false;
    bool any_est = false;
    bool any_est_routing = false;
    bool any_est_access = false;
    double fixed_total_ms = 0.0;
    double fixed_total_noise = 0.0;
    int min_attn_dev_kv = std::numeric_limits<int>::max();
    std::vector<InvariantAttnTerm> attn_terms;
    size_t used_terms = 0;
    uint64_t lru_stamp = 0;
  };
  std::array<CtxInvariantSlot, kMaxInvSlots> inv_slots{};
  uint64_t inv_lru_counter = 0;
  ScheduleScratch schedule;

  void reserve(size_t max_work_passes, size_t n_layers, size_t max_experts, size_t max_stages_per_layer,
               size_t max_slots, size_t max_cpu_stages = 0, size_t min_ram_intervals = 0) {
    const size_t mp = std::max<size_t>(1, std::min(max_work_passes, kMaxWindowPasses));
    const size_t nl = std::max<size_t>(1, n_layers);
    const size_t ms = std::max<size_t>(4, max_stages_per_layer);
    per_pass_work.resize(std::max(per_pass_work.size(), mp));
    for (auto& pass_vec : per_pass_work) {
      pass_vec.resize(std::max(pass_vec.size(), nl));
      for (auto& lw : pass_vec) {
        lw.stages.reserve(ms);
        lw.rows_per_expert.reserve(max_experts);
      }
    }
    class_work_scratch.resize(std::max(class_work_scratch.size(), nl));
    for (auto& lw : class_work_scratch) {
      lw.stages.reserve(ms);
      lw.rows_per_expert.reserve(max_experts);
    }
    class_ms_scratch.reserve(nl);
    class_noise_scratch.reserve(nl);
    for (auto& sl : inv_slots) {
      sl.attn_terms.resize(std::max(sl.attn_terms.size(), nl));
      for (auto& at : sl.attn_terms) {
        at.tmpl_stage.stage_id.reserve(31);
        at.tmpl_stage.kernel.reserve(31);
        at.tmpl_stage.depends_on.reserve(4);
      }
    }
    const size_t total_stages = (mp + 1) * nl * ms;
    const size_t pool_stages = mp * nl * ms;
    const size_t want_cpu = (max_experts > 0) ? std::min(pool_stages, max_cpu_stages) : 0;
    size_t have_cpu = 0;
    for (const auto& ws : stage_pool) {
      if (ws.cpu_items.capacity() >= max_experts && max_experts > 0) ++have_cpu;
    }
    for (const auto& pv : per_pass_work) {
      for (const auto& lw : pv) {
        for (const auto& ws : lw.stages) {
          if (ws.cpu_items.capacity() >= max_experts && max_experts > 0) ++have_cpu;
        }
      }
    }
    stage_pool.reserve(total_stages);
    while (stage_pool.size() < total_stages) {
      interfaces::WorkStage ws;
      ws.stage_id.reserve(31);
      ws.kernel.reserve(31);
      ws.depends_on.reserve(4);
      if (have_cpu < want_cpu) {
        ws.cpu_items.reserve(max_experts);
        ++have_cpu;
      }
      stage_pool.push_back(std::move(ws));
    }
    if (have_cpu < want_cpu) {
      for (auto& ws : stage_pool) {
        if (have_cpu >= want_cpu) break;
        if (ws.cpu_items.capacity() < max_experts) {
          ws.cpu_items.reserve(max_experts);
          ++have_cpu;
        }
      }
    }
    chunks.reserve(mp);
    routing.rows_per_expert.resize(std::max(routing.rows_per_expert.size(), nl));
    scalar_routing.resize(std::max(scalar_routing.size(), nl));
    for (auto& rv : routing.rows_per_expert) rv.reserve(max_experts);
    work_input.placement.gpu_experts.reserve(max_experts);
    work_input.placement.cold_expert_indices.reserve(max_experts);
    schedule.reserve(pool_stages, pool_stages * 4, std::max<size_t>(1, max_slots), min_ram_intervals);
  }

  size_t allocated_bytes() const {
    auto stage_bytes = [](const interfaces::WorkStage& ws) -> size_t {
      return ws.stage_id.capacity() + ws.kernel.capacity() + ws.depends_on.capacity() * sizeof(int) +
             ws.cpu_items.capacity() * sizeof(interfaces::WorkStage::CpuWorkItem);
    };
    size_t bytes = 0;
    bytes += per_pass_work.capacity() * sizeof(std::vector<interfaces::LayerWork>);
    for (const auto& pv : per_pass_work) {
      bytes += pv.capacity() * sizeof(interfaces::LayerWork);
      for (const auto& lw : pv) {
        bytes += lw.stages.capacity() * sizeof(interfaces::WorkStage);
        for (const auto& ws : lw.stages) bytes += stage_bytes(ws);
        bytes += lw.rows_per_expert.capacity() * sizeof(double);
      }
    }
    bytes += stage_pool.capacity() * sizeof(interfaces::WorkStage);
    for (const auto& ws : stage_pool) bytes += stage_bytes(ws);
    bytes += chunks.capacity() * sizeof(ChunkView);
    bytes += routing.rows_per_expert.capacity() * sizeof(std::vector<double>);
    bytes += scalar_routing.capacity() * sizeof(interfaces::LayerWorkInput::ScalarExpertSummary);
    for (const auto& rv : routing.rows_per_expert) bytes += rv.capacity() * sizeof(double);
    bytes += work_input.placement.gpu_experts.capacity() * sizeof(int);
    bytes += work_input.placement.cold_expert_indices.capacity() * sizeof(int);
    bytes += class_work_scratch.capacity() * sizeof(interfaces::LayerWork);
    for (const auto& lw : class_work_scratch) {
      bytes += lw.stages.capacity() * sizeof(interfaces::WorkStage);
      for (const auto& ws : lw.stages) bytes += stage_bytes(ws);
      bytes += lw.rows_per_expert.capacity() * sizeof(double);
    }
    bytes += class_ms_scratch.capacity() * sizeof(double);
    bytes += class_noise_scratch.capacity() * sizeof(double);
    for (const auto& sl : inv_slots) {
      bytes += sl.attn_terms.capacity() * sizeof(InvariantAttnTerm);
      for (const auto& at : sl.attn_terms) bytes += stage_bytes(at.tmpl_stage);
    }
    bytes += schedule.allocated_bytes();
    return bytes;
  }
};

// Dtypes for one pass's execution shape (from the model via core/exec).
struct PassDtypes {
  flyx_dtype weight = FLYX_DT_BF16;
  flyx_dtype compute = FLYX_DT_BF16;
  flyx_dtype kv = FLYX_DT_BF16;
  bool operator==(const PassDtypes&) const = default;
};

// Pass pricer seam (section 13). One instance prices every candidate of one
// table build: it holds the kind-filtered SpeedTable view, the baked state,
// the expert-touch series, and the model callback.
class PassPricer {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  StageBound resident_decode_graph_time(const OffloadPlan& plan, int context_pos, const PlanTrafficOverlay* quote,
                                       std::span<const interfaces::LayerPlacementInput> inputs) const;

  PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkFn layer_work,
             std::optional<int> buffer_count = std::nullopt, PassDtypes dtypes = PassDtypes{});
  PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkIntoFn layer_work_into,
             std::optional<int> buffer_count = std::nullopt, PassDtypes dtypes = PassDtypes{});
  PassPricer(const PassPricer& o);
  PassPricer& operator=(const PassPricer& o);
  PassPricer(PassPricer&& o) noexcept;
  PassPricer& operator=(PassPricer&& o) noexcept;
  ~PassPricer() = default;

  void rebind_baked(const BakedState& baked) {
    baked_ = &baked;
    residency_valid_ = baked.validate_expert_residency(&residency_validation_err_);
    refresh_resident_decode_graph_cache();
  }
  void set_branch_points_fn(LayerWorkBranchPointsFn fn) { branch_points_fn_ = std::move(fn); }
  void set_stage_kernels(std::vector<std::pair<std::string, std::string>> kernels) {
    stage_kernels_ = std::move(kernels);
  }

  // Router-hit recording hook (fill-as-run feeds it from Step 4; tests feed it
  // directly). Enters pricing once >= 2 units are recorded at that row count.
  void record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point);
  // Backend refine_fetches recording hook (same >= 2-unit rule): measured
  // mean fetched pairs/row and transfers/round at that row count.
  void record_refine_fetch(int layer, const RefineFetchPoint& point);

  // Computes one layer's placement input with L2 per-candidate overlay applied.
  interfaces::LayerPlacementInput resolved_layer_input(const OffloadPlan& plan, int layer,
                                                       const PlanTrafficOverlay* quote = nullptr) const;

  // Collects model-reported KernelScope branch points for `plan` across all
  // layers (section 5: edges come from the code that branches).
  void collect_branch_points(const OffloadPlan& plan, const PlanTrafficOverlay* quote, int rows_max, int64_t ctx_max,
                             std::vector<int>& row_edges, std::vector<int64_t>& ctx_edges) const;

  // Builds per-pass LayerWork for inspection by PlanTable::build's coverage proof.
  bool build_single_pass_work(const OffloadPlan& plan, const PassShape& shape, const PlanTrafficOverlay* quote,
                              std::vector<interfaces::LayerWork>& out_layers,
                              std::vector<interfaces::WorkStage>* stage_pool = nullptr,
                              std::string* err = nullptr) const;
  bool build_passes_work(const OffloadPlan& plan, std::span<const PassShape> passes, const PlanTrafficOverlay* quote,
                         std::vector<std::vector<interfaces::LayerWork>>& out, std::string* err = nullptr) const;

  // Builds a pre-grouped, pre-bucketed class layout for one program once at
  // PlanPrices::build time so plain prefill evaluates each layer class once.
  bool build_cached_program_layout(const OffloadPlan& plan,
                                   std::span<const interfaces::LayerPlacementInput> inputs,
                                   const std::string& pkey,
                                   std::span<const interfaces::LayerWork> probe_lw_1,
                                   std::span<const interfaces::LayerWork> probe_lw_w,
                                   CachedProgramLayout& out, int probe_w = 0) const;

  // Prices the COMPLETE pass list in one schedule (preserving layer_by_layer
  // weight upload amortization and cross-pass KV dependencies). Routes stage
  // and PCIe lookups through TimeSource. Zero-alloc when `scratch`,
  // `precomputed_inputs`, and `precomputed_pkey` are supplied with a
  // LayerWorkIntoFn and `bounds_out == nullptr`.
  PricedTime passes_time(const OffloadPlan& plan, std::span<const PassShape> passes,
                         std::vector<StageTimeBound>* bounds_out = nullptr,
                         const PlanTrafficOverlay* quote = nullptr, PassPricerScratch* scratch = nullptr,
                         std::span<const interfaces::LayerPlacementInput> precomputed_inputs = {},
                         const std::string* precomputed_pkey = nullptr,
                         const CachedProgramLayout* cached_layout = nullptr) const;

  // Single-pass convenience forwarding to passes_time({shape}).
  PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape,
                       std::vector<StageTimeBound>* bounds_out = nullptr,
                       const PlanTrafficOverlay* quote = nullptr) const;

  // Single-pass augmented DAG probe for PlanPrices::build certified affine
  // pieces and critical-path trace (Section 5 R5).
  PassAffineProbe probe_single_pass_affine(
      const OffloadPlan& plan, const PassShape& shape, const PlanTrafficOverlay* quote,
      PassPricerScratch& scratch,
      std::span<const interfaces::LayerPlacementInput> precomputed_inputs = {},
      const std::string* precomputed_pkey = nullptr) const;

  // Plain-data breakpoints and series traces (keeps PlanTable free of TimeSource reach-ins).
  std::vector<SeriesBreakpoint> breakpoints() const;
  std::span<const int> context_breakpoints() const noexcept { return context_breakpoints_; }
  std::vector<int> expert_touch_widths() const { return touch_.measured_row_widths(); }
  std::vector<SeriesTraceEntry> series_traces() const;
  BatchKind batch_kind() const { return time_.kind(); }
  const TimeSource& time_source() const { return time_; }
  const SpeedTable& filtered_speed() const { return filtered_speed_; }
  const std::vector<LogicalMeasurementSeries>& series_index() const noexcept { return series_index_; }
  const RefineFetchSource& rfetch_source() const noexcept { return rfetch_; }
  const BakedState& baked() const { return *baked_; }
  const std::optional<int>& buffer_count() const { return buffer_count_; }
  bool has_measured_blocks() const { return !filtered_speed_.measured_block_ms.empty(); }
  bool has_measured_blocks_for(const std::string& pkey) const {
    for (const auto& s : filtered_speed_.measured_block_ms) {
      if (s.placement_id == pkey && s.cpu_threads == baked_->cpu_threads && !s.kernel.empty() &&
          std::isfinite(s.max_ms) && s.max_ms >= 0 && std::isfinite(s.min_ms) && s.min_ms >= 0 &&
          s.min_ms <= s.max_ms + 1e-12) {
        return true;
      }
    }
    return false;
  }

 private:
  void init_from(const BakedState& baked, const SpeedTable& speed, BatchKind kind);
  void refresh_resident_decode_graph_cache();
  const BakedState* baked_ = nullptr;
  SpeedTable filtered_speed_;
  TimeSource time_;
  interfaces::WorkStage resident_decode_graph_stage_;
  int32_t resident_decode_graph_bucket_ = -1;
  std::vector<LogicalMeasurementSeries> series_index_;
  std::vector<int> context_breakpoints_;
  LayerWorkFn layer_work_;
  LayerWorkIntoFn layer_work_into_;
  LayerWorkBranchPointsFn branch_points_fn_;
  std::vector<std::pair<std::string, std::string>> stage_kernels_;
  ExpertTouchSource touch_;
  RefineFetchSource rfetch_;
  std::optional<int> buffer_count_;
  PassDtypes dtypes_;
  bool residency_valid_ = true;
  std::string residency_validation_err_;
};

// Section-14 decided name: the free pass_time forwards to the seam.
inline PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape, const PassPricer& pricer) {
  return pricer.pass_time(plan, shape);
}

}  // namespace flyx::plan
