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
#include "core/plan/stage_schedule.h"
#include "core/plan/split_passes.h"
#include "core/plan/time_source.h"
namespace flyx::plan {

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
// real per-layer descriptor) or by tests (fixed LayerDims). Replaces the
// deleted L2 LayerWorkSource with the pricer-owned shape.
using LayerWorkFn =
    std::function<std::optional<interfaces::LayerWork>(int layer, const interfaces::LayerWorkInput&)>;

// Dtypes for one pass's execution shape (from the model via core/exec).
struct PassDtypes {
  flyx_dtype weight = FLYX_DT_BF16;
  flyx_dtype compute = FLYX_DT_BF16;
  flyx_dtype kv = FLYX_DT_BF16;
  bool operator==(const PassDtypes&) const = default;
};

// Pass pricer seam (section 13). One instance prices every candidate of one
// table build: it holds the kind-filtered SpeedTable view, the baked state,
// the expert-touch series, and the model callback. Build-path only.
class PassPricer {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  PassPricer(const BakedState& baked, const SpeedTable& speed, BatchKind kind, LayerWorkFn layer_work,
             std::optional<int> buffer_count = std::nullopt, PassDtypes dtypes = PassDtypes{});
  PassPricer(const PassPricer& o);
  PassPricer& operator=(const PassPricer& o);
  PassPricer(PassPricer&& o) noexcept;
  PassPricer& operator=(PassPricer&& o) noexcept;
  ~PassPricer() = default;

  void rebind_baked(const BakedState& baked) { baked_ = &baked; }

  // Router-hit recording hook (fill-as-run feeds it from Step 4; tests feed it
  // directly). Enters pricing once >= 2 units are recorded at that row count.
  void record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point);

  // Prices the COMPLETE pass list in one schedule (preserving layer_by_layer
  // weight upload amortization and cross-pass KV dependencies).
  PricedTime passes_time(const OffloadPlan& plan, std::span<const PassShape> passes,
                         std::vector<StageTimeBound>* bounds_out = nullptr) const;

  // Single-pass convenience forwarding to passes_time({shape}).
  PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape,
                       std::vector<StageTimeBound>* bounds_out = nullptr) const;

  // Plain-data breakpoints and series traces (keeps PlanTable free of TimeSource reach-ins).
  std::vector<SeriesBreakpoint> breakpoints() const;
  std::vector<SeriesTraceEntry> series_traces() const;
  BatchKind batch_kind() const { return time_.kind(); }
  const TimeSource& time_source() const { return time_; }
  const BakedState& baked() const { return *baked_; }

 private:
  const BakedState* baked_ = nullptr;
  SpeedTable filtered_speed_;
  TimeSource time_;
  std::vector<LogicalMeasurementSeries> series_index_;
  LayerWorkFn layer_work_;
  ExpertTouchSource touch_;
  std::optional<int> buffer_count_;
  PassDtypes dtypes_;
};

// Section-14 decided name: the free pass_time forwards to the seam.
inline PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape, const PassPricer& pricer) {
  return pricer.pass_time(plan, shape);
}

}  // namespace flyx::plan
