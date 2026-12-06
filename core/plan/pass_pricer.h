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

  // Router-hit recording hook (fill-as-run feeds it from Step 4; tests feed it
  // directly). Tightens the expert-touch bound; never loosens it.
  void record_expert_touch(int layer, int resident_experts, const ExpertTouchPoint& point);

  // pass_time(P, shape): per-layer LayerWorkInput from layer_inputs_for (plan
  // field to model input), expert rows from the section-6 bound (Commit 2
  // seam), stages scheduled by dependencies; each stage's time is the two-rule
  // bound from its KernelScope/TransferScope series. Shared RAM bandwidth
  // applies where CPU expert work and DMA overlap (from the schedule).
  // layer_by_layer order streams each non-resident layer once across all
  // passes (stage flags; no special case here). bounds_out (null: skip)
  // receives the per-stage bounds behind the price, for the plan trace.
  PricedTime pass_time(const OffloadPlan& plan, const PassShape& shape,
                       std::vector<StageTimeBound>* bounds_out = nullptr) const;

  const TimeSource& time_source() const { return time_; }
  const BakedState& baked() const { return *baked_; }

 private:
  const BakedState* baked_ = nullptr;
  SpeedTable filtered_speed_;
  TimeSource time_;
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
