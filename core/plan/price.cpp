// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit price (2D offload): definitions. See price.h.
#include "core/plan/price.h"

namespace flyx::plan {

PricedTime price(const BakedState& baked, const OffloadPlan& plan, int context_pos, int rows,
                const PassPricer& pricer, const MoveCost& moves, const PassRules& rules) {
  PricedTime out;
  if (rows <= 0 || context_pos < 0) {
    out.missing = "unmeasured scope: price needs positive rows and non-negative context";
    return out;
  }
  const PricedTime out_move = moves.ms(baked, plan);
  if (!out_move.ok) return out_move;
  const PassList passes = split_passes(context_pos, rows, plan.rows_per_pass, rules);
  if (passes.passes.empty()) {
    out.missing = "unmeasured scope: split_passes refuses this unit (check width and rules)";
    return out;
  }
  double ms = out_move.ms;
  bool proven = out_move.proven;
  for (const auto& pass : passes.passes) {
    const PricedTime priced = pricer.pass_time(plan, pass);
    if (!priced.ok) return priced;
    ms += priced.ms;
    proven = proven && priced.proven;
  }
  const PricedTime back = moves.ms(plan, baked);
  if (!back.ok) return back;
  out.ok = true;
  out.ms = ms + back.ms;
  out.proven = proven && back.proven;
  return out;
}

}  // namespace flyx::plan
