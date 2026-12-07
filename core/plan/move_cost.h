// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Move cost (2D offload): what changing residency costs. Section 4 of
// docs/design/offload-plan.md: residency_change_ms(shrink, evict_bytes) +
// residency_change_ms(grow, reload_bytes), plus graph_capture_ms when the move
// invalidates graphs or the plan lacks a cached graph. Section 13 seam: one
// small interface, exactly one implementation today, dedicated unit tests in
// tests/core/plan/move_cost_test.cpp. Pure plain data in and out: no backend
// calls, no clocks.
#pragma once

#include <string>

#include "core/plan/baked_state.h"
#include "core/plan/memory_table.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/plan_facts.h"
#include "core/plan/time_source.h"

namespace flyx::plan {

class MoveCost {
 public:
  static const char* implementation_name();  // recorded in PlanPrices, printed in logs/trace

  explicit MoveCost(const TimeSource& time);

  void rebind(const TimeSource& time) { time_ = &time; }

  // Price an explicit MoveList (moves_before or moves_after). When
  // `allow_ideal_pcie` is true (Optimal solve), moves marked `ideal_pcie` are
  // priced at the measured raw PCIe series and `used_ideal_pcie_out` is set.
  PricedTime price_move_list(const MoveList& moves, const PlanFacts& facts, const PlanState& state,
                             const OffloadPlan* destination_graph_plan, bool check_graph_capture,
                             bool allow_ideal_pcie, bool* used_ideal_pcie_out = nullptr) const;

  // Residency part plus graph capture validated through TimeSource.
  PricedTime ms(const BakedState& from, const OffloadPlan& to,
                const PlanTrafficOverlay* quote = nullptr) const;
  PricedTime ms(const OffloadPlan& from, const BakedState& to,
                const PlanTrafficOverlay* quote = nullptr) const;

 private:
  const TimeSource* time_ = nullptr;
};

}  // namespace flyx::plan
