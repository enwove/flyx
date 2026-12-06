// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit price (2D offload): one unit's price under the current residency.
// Section 1 of docs/design/offload-plan.md: price(P, c, r) = move(R0 -> P)
// + sum over passes + move(P -> R0). The passes come from split_passes, the
// exact single function the price and the executor share. Pure plain data in
// and out: no backend calls, no clocks.
#pragma once

#include <utility>
#include <vector>

#include "core/plan/baked_state.h"
#include "core/plan/move_cost.h"
#include "core/plan/offload_plan.h"
#include "core/plan/pass_pricer.h"
#include "core/plan/split_passes.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

// Exact breakdown of one unit's price (used by both price() and PlanTable).
struct UnitPriceBreakdown {
  PricedTime total;
  double move_out_ms = 0;
  double pass_ms = 0;
  double move_back_ms = 0;
  std::vector<StageTimeBound> bounds;
};

// One unit's full price breakdown for a WorkKey: moves around the complete
// pass list scheduled in one shot (preserving layer_by_layer amortization and
// cross-pass KV visibility). Both price(), price_fused(), and PlanTable share
// this exact function.
UnitPriceBreakdown price_detailed(const BakedState& baked, const OffloadPlan& plan, const WorkKey& key,
                                  const PassPricer& pricer, const MoveCost& moves, const PassRules& rules,
                                  bool collect_bounds = false);

// One unit's price for a candidate plan: the residency round trip around the
// priced passes. Unpriceable anywhere (unquoted move, unmeasured stage,
// unmeasured series) refuses with the exact missing scope.
PricedTime price(const BakedState& baked, const OffloadPlan& plan, int context_pos, int rows,
                const PassPricer& pricer, const MoveCost& moves, const PassRules& rules);

// One fused decode launch's price: a single residency round trip around the
// fused launch keyed by (R, A). Moves are per-unit (one round trip for the
// whole launch); attention is per-request exact (total pairs A), so 1+3 vs
// 2+2 rows at the same context price differently. Unpriceable anywhere refuses.
PricedTime price_fused(const BakedState& baked, const OffloadPlan& plan,
                       const std::vector<std::pair<int, int>>& requests, const PassPricer& pricer,
                       const MoveCost& moves, const PassRules& rules);

}  // namespace flyx::plan
