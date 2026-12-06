// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): what changing residency costs. Section 4 of
// docs/design/offload-plan.md: residency_change_ms(shrink, evict_bytes) +
// residency_change_ms(grow, reload_bytes), plus graph_capture_ms when the move
// invalidates graphs or the plan lacks a cached graph. Section 13 seam: one
// small interface, exactly one implementation today, dedicated unit tests in
// tests/core/plan/move_cost_test.cpp. VMM remap, layer rings, or a faster move
// path would replace it here. Pure plain data in and out: move byte quotes
// come from the BakedState (populated from QuotedCandidate at table build),
// no backend calls, no clocks.
#pragma once

#include "core/plan/baked_state.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

// Move cost seam (section 13). move(A -> A) = 0 when the plan's graph is
// already cached; a plan without a cached graph pays graph_capture_ms once.
class MoveCost {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  MoveCost(const TimeSource& time, double graph_capture_ms);

  // Residency part plus graph capture. Missing L2 move bytes refuse naming
  // the pair; an unmeasured residency series refuses naming its scope.
  PricedTime ms(const BakedState& from, const OffloadPlan& to) const;
  PricedTime ms(const OffloadPlan& from, const BakedState& to) const;

 private:
  const TimeSource* time_ = nullptr;
  double graph_capture_ms_ = 0;
};

}  // namespace flyx::plan
