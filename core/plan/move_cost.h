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

struct QuotedCandidate;

// Move cost seam (section 13). Outward A -> B: residency_change_ms +
// graph_capture_ms once when the destination plan lacks a cached graph or
// the move invalidates graphs. Return B -> R0: 0 when B has R0's residency,
// else residency_change_ms + graph_capture_ms only if the return invalidates
// graphs or the actual destination graph (experts, rows_per_pass, cold_path,
// order) lacks a cached graph (never matches an arbitrary cached graph with
// the same experts_per_layer alone, and never double-charges).
class MoveCost {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  explicit MoveCost(const TimeSource& time);

  void rebind(const TimeSource& time) { time_ = &time; }

  // Residency part plus graph capture validated through TimeSource. When
  // `quote != nullptr`, uses that QuotedCandidate's L2-issued directional move
  // bytes and return graph identity directly. Missing L2 move bytes refuse
  // naming the pair; an unmeasured residency or capture cost refuses naming its
  // scope.
  PricedTime ms(const BakedState& from, const OffloadPlan& to,
                const QuotedCandidate* quote = nullptr) const;
  PricedTime ms(const OffloadPlan& from, const BakedState& to,
                const QuotedCandidate* quote = nullptr) const;

 private:
  const TimeSource* time_ = nullptr;
};

}  // namespace flyx::plan
