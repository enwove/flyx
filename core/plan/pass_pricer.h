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
#include "core/plan/split_passes.h"
#include "core/plan/stage_schedule.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

struct QuotedCandidate;

// Plain-data breakpoint summary extracted by PassPricer for PlanTable::build
// (keeps PlanTable from reaching into TimeSource internals).
struct SeriesBreakpoint {
  bool is_rows = true;  // true: rows-varying; false: context_length-varying
  int fixed_rows = 0;
  int fixed_context_pos = 0;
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

// Reusable caller-owned scratch for zero-allocation PassPricer::passes_time
// (embedded in PickScratch and pre-reserved by PlanTable::init_scratch).
struct PassPricerScratch {
  std::vector<std::vector<interfaces::LayerWork>> per_pass_work;
  std::vector<interfaces::WorkStage> stage_pool;
  std::vector<ChunkView> chunks;
  interfaces::ExpertRowCounts routing;
  interfaces::LayerWorkInput work_input;
  ScheduleScratch schedule;

  void reserve(size_t max_passes, size_t n_layers, size_t max_experts, size_t max_stages_per_layer,
               size_t max_slots) {
    const size_t mp = std::max<size_t>(1, max_passes);
    const size_t nl = std::max<size_t>(1, n_layers);
    const size_t ms = std::max<size_t>(1, max_stages_per_layer);
    per_pass_work.resize(std::max(per_pass_work.size(), mp));
    for (auto& pass_vec : per_pass_work) {
      pass_vec.resize(std::max(pass_vec.size(), nl));
      for (auto& lw : pass_vec) {
        lw.stages.reserve(ms);
        lw.rows_per_expert.reserve(max_experts);
      }
    }
    const size_t total_stages = mp * nl * ms;
    stage_pool.reserve(total_stages);
    while (stage_pool.size() < total_stages) {
      interfaces::WorkStage ws;
      ws.depends_on.reserve(4);
      ws.cpu_items.reserve(max_experts);
      stage_pool.push_back(std::move(ws));
    }
    chunks.reserve(mp);
    routing.rows_per_expert.resize(std::max(routing.rows_per_expert.size(), nl));
    for (auto& rv : routing.rows_per_expert) rv.reserve(max_experts);
    work_input.placement.gpu_experts.reserve(max_experts);
    work_input.placement.cold_expert_indices.reserve(max_experts);
    schedule.reserve(total_stages, total_stages * 4, std::max<size_t>(1, max_slots));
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

  PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkFn layer_work,
             std::optional<int> buffer_count = std::nullopt, PassDtypes dtypes = PassDtypes{});
  PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkIntoFn layer_work_into,
             std::optional<int> buffer_count = std::nullopt, PassDtypes dtypes = PassDtypes{});
  PassPricer(const PassPricer& o);
  PassPricer& operator=(const PassPricer& o);
  PassPricer(PassPricer&& o) noexcept;
  PassPricer& operator=(PassPricer&& o) noexcept;
  ~PassPricer() = default;

  void rebind_baked(const BakedState& baked) { baked_ = &baked; }
  void set_branch_points_fn(LayerWorkBranchPointsFn fn) { branch_points_fn_ = std::move(fn); }

  // Router-hit recording hook (fill-as-run feeds it from Step 4; tests feed it
  // directly). Enters pricing once >= 2 units are recorded at that row count.
  void record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point);

  // Computes one layer's placement input with L2 per-candidate overlay applied.
  interfaces::LayerPlacementInput resolved_layer_input(const OffloadPlan& plan, int layer,
                                                       const QuotedCandidate* quote = nullptr) const;

  // Collects model-reported KernelScope branch points for `plan` across all
  // layers (section 5: edges come from the code that branches).
  void collect_branch_points(const OffloadPlan& plan, const QuotedCandidate* quote, int rows_max, int64_t ctx_max,
                             std::vector<int>& row_edges, std::vector<int64_t>& ctx_edges) const;

  // Builds per-pass LayerWork for inspection by PlanTable::build's coverage proof.
  bool build_passes_work(const OffloadPlan& plan, std::span<const PassShape> passes, const QuotedCandidate* quote,
                         std::vector<std::vector<interfaces::LayerWork>>& out, std::string* err = nullptr) const;

  // Prices the COMPLETE pass list in one schedule (preserving layer_by_layer
  // weight upload amortization and cross-pass KV dependencies). Routes stage
  // and PCIe lookups through TimeSource. Zero-alloc when `scratch`,
  // `precomputed_inputs`, and `precomputed_pkey` are supplied with a
  // LayerWorkIntoFn and `bounds_out == nullptr`.
  PricedTime passes_time(const OffloadPlan& plan, std::span<const PassShape> passes,
                         std::vector<StageTimeBound>* bounds_out = nullptr,
                         const QuotedCandidate* quote = nullptr, PassPricerScratch* scratch = nullptr,
                         std::span<const interfaces::LayerPlacementInput> precomputed_inputs = {},
                         const std::string* precomputed_pkey = nullptr) const;

  // Single-pass convenience forwarding to passes_time({shape}).
  PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape,
                       std::vector<StageTimeBound>* bounds_out = nullptr,
                       const QuotedCandidate* quote = nullptr) const;

  // Plain-data breakpoints and series traces (keeps PlanTable free of TimeSource reach-ins).
  std::vector<SeriesBreakpoint> breakpoints() const;
  std::vector<int> expert_touch_widths() const { return touch_.measured_row_widths(); }
  std::vector<SeriesTraceEntry> series_traces() const;
  BatchKind batch_kind() const { return time_.kind(); }
  const TimeSource& time_source() const { return time_; }
  const BakedState& baked() const { return *baked_; }
  const std::optional<int>& buffer_count() const { return buffer_count_; }

 private:
  void init_from(const BakedState& baked, const SpeedTable& speed, BatchKind kind);

  const BakedState* baked_ = nullptr;
  SpeedTable filtered_speed_;
  TimeSource time_;
  std::vector<LogicalMeasurementSeries> series_index_;
  LayerWorkFn layer_work_;
  LayerWorkIntoFn layer_work_into_;
  LayerWorkBranchPointsFn branch_points_fn_;
  ExpertTouchSource touch_;
  std::optional<int> buffer_count_;
  PassDtypes dtypes_;
};

// Section-14 decided name: the free pass_time forwards to the seam.
inline PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape, const PassPricer& pricer) {
  return pricer.pass_time(plan, shape);
}

}  // namespace flyx::plan
