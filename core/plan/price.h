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

namespace flyx::plan {

// One unit's price for a candidate plan: the residency round trip around the
// priced passes. Unpriceable anywhere (unquoted move, unmeasured stage,
// unmeasured series) refuses with the exact missing scope.
PricedTime price(const BakedState& baked, const OffloadPlan& plan, int context_pos, int rows,
                const PassPricer& pricer, const MoveCost& moves, const PassRules& rules);

// One fused decode launch's price: a single residency round trip around the
// per-request passes. Moves are per-unit (one round trip for the whole
// launch); attention is per-request exact (total pairs A), so 1+3 vs 2+2 rows
// at the same context price differently. Unpriceable anywhere refuses.
PricedTime price_fused(const BakedState& baked, const OffloadPlan& plan,
                       const std::vector<std::pair<int, int>>& requests, const PassPricer& pricer,
                       const MoveCost& moves, const PassRules& rules);

}  // namespace flyx::plan
