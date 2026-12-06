// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit price (2D offload): definitions. See price.h.
#include "core/plan/price.h"

#include <utility>
#include <vector>

namespace flyx::plan {

UnitPriceBreakdown price_detailed(const BakedState& baked, const OffloadPlan& plan, const WorkKey& key,
                                  const PassPricer& pricer, const MoveCost& moves, const PassRules& rules,
                                  bool collect_bounds) {
  UnitPriceBreakdown out;
  if (key.rows <= 0 || (key.kind == BatchKind::single && key.context_length < 0) ||
      !(key.attention_work > 0)) {
    out.total.missing = "unmeasured scope: price needs positive rows and valid context/attention_work";
    return out;
  }
  const PricedTime out_move = moves.ms(baked, plan);
  if (!out_move.ok) {
    out.total = out_move;
    return out;
  }
  const PassList passes = split_passes(key, plan, rules);
  if (passes.passes.empty()) {
    out.total.missing = "unmeasured scope: split_passes refuses this unit (check width and rules)";
    return out;
  }
  const PricedTime passes_time =
      pricer.passes_time(plan, passes.passes, collect_bounds ? &out.bounds : nullptr);
  if (!passes_time.ok) {
    out.total = passes_time;
    return out;
  }
  const PricedTime back = moves.ms(plan, baked);
  if (!back.ok) {
    out.total = back;
    return out;
  }
  out.move_out_ms = out_move.ms;
  out.pass_ms = passes_time.ms;
  out.move_back_ms = back.ms;
  out.total.ok = true;
  out.total.ms = out_move.ms + passes_time.ms + back.ms;
  out.total.proven = out_move.proven && passes_time.proven && back.proven;
  return out;
}

PricedTime price(const BakedState& baked, const OffloadPlan& plan, int context_pos, int rows,
                const PassPricer& pricer, const MoveCost& moves, const PassRules& rules) {
  return price_detailed(baked, plan, make_single_key(rows, context_pos), pricer, moves, rules, false).total;
}

PricedTime price_fused(const BakedState& baked, const OffloadPlan& plan,
                       const std::vector<std::pair<int, int>>& requests, const PassPricer& pricer,
                       const MoveCost& moves, const PassRules& rules) {
  if (requests.empty()) {
    PricedTime out;
    out.missing = "unmeasured scope: fused unit needs at least one request";
    return out;
  }
  for (const auto& [rows, context] : requests) {
    if (rows <= 0 || context < 0) {
      PricedTime out;
      out.missing = "unmeasured scope: fused request needs positive rows and non-negative context";
      return out;
    }
  }
  const WorkKey key = make_work_key(BatchKind::fused_decode, requests);
  return price_detailed(baked, plan, key, pricer, moves, rules, false).total;
}

}  // namespace flyx::plan
