// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unit price (2D offload): definitions. See price.h.
#include "core/plan/price.h"

#include <utility>
#include <vector>

namespace flyx::plan {

UnitPriceBreakdown price_detailed(const BakedState& baked, const OffloadPlan& plan, const WorkKey& key,
                                  const PassPricer& pricer, const MoveCost& moves, const PassRules& rules,
                                  bool collect_bounds, const QuotedCandidate* quote, PassPricerScratch* scratch,
                                  std::vector<PassShape>* pass_buf, const PrecomputedMove* precomputed_move,
                                  std::span<const interfaces::LayerPlacementInput> precomputed_inputs,
                                  const std::string* precomputed_pkey) {
  UnitPriceBreakdown out;
  if (key.rows <= 0 || (key.kind == BatchKind::single && key.context_length < 0) ||
      (key.kind == BatchKind::fused_decode && key.requests.empty())) {
    out.total.missing = "unmeasured scope: price needs positive rows and valid context/requests";
    return out;
  }
  double move_out_ms = 0;
  double move_back_ms = 0;
  double move_out_noise_ms = 0;
  double move_back_noise_ms = 0;
  bool moves_proven = true;
  if (precomputed_move != nullptr) {
    if (!precomputed_move->ok) {
      out.total.missing = "unmeasured scope: precomputed move refused";
      return out;
    }
    move_out_ms = precomputed_move->move_out_ms;
    move_back_ms = precomputed_move->move_back_ms;
    move_out_noise_ms = precomputed_move->move_out_noise_ms;
    move_back_noise_ms = precomputed_move->move_back_noise_ms;
    moves_proven = precomputed_move->proven;
  } else {
    const PricedTime out_move = moves.ms(baked, plan, quote);
    if (!out_move.ok) {
      out.total = out_move;
      return out;
    }
    const PricedTime back = moves.ms(plan, baked, quote);
    if (!back.ok) {
      out.total = back;
      return out;
    }
    move_out_ms = out_move.ms;
    move_back_ms = back.ms;
    move_out_noise_ms = out_move.noise_ms;
    move_back_noise_ms = back.noise_ms;
    moves_proven = out_move.proven && back.proven;
  }

  PassList local_passes;
  std::vector<PassShape>& passes_vec = pass_buf ? *pass_buf : local_passes.passes;
  split_passes_into(key, plan, rules, passes_vec);
  if (passes_vec.empty()) {
    out.total.missing =
        key.kind == BatchKind::fused_decode
            ? "unmeasured scope: split_passes refuses fused_decode candidate with rows_per_pass < R"
            : "unmeasured scope: split_passes refuses this unit (check width and rules)";
    return out;
  }
  const PricedTime passes_time =
      pricer.passes_time(plan, passes_vec, collect_bounds ? &out.bounds : nullptr, quote, scratch,
                         precomputed_inputs, precomputed_pkey);
  if (!passes_time.ok) {
    out.total = passes_time;
    return out;
  }
  out.move_out_ms = move_out_ms;
  out.pass_ms = passes_time.ms;
  out.move_back_ms = move_back_ms;
  out.move_out_noise_ms = move_out_noise_ms;
  out.pass_noise_ms = passes_time.noise_ms;
  out.move_back_noise_ms = move_back_noise_ms;
  out.total.ok = true;
  out.total.ms = move_out_ms + passes_time.ms + move_back_ms;
  out.total.noise_ms = move_out_noise_ms + passes_time.noise_ms + move_back_noise_ms;
  out.total.proven = moves_proven && passes_time.proven;
  return out;
}

PricedTime price(const BakedState& baked, const OffloadPlan& plan, int context_pos, int rows,
                const PassPricer& pricer, const MoveCost& moves, const PassRules& rules) {
  return price_detailed(baked, plan, make_single_key(rows, context_pos), pricer, moves, rules, false).total;
}

PricedTime price_fused(const BakedState& baked, const OffloadPlan& plan,
                       std::span<const RequestShape> requests, const PassPricer& pricer,
                       const MoveCost& moves, const PassRules& rules) {
  if (requests.empty()) {
    PricedTime out;
    out.missing = "unmeasured scope: fused unit needs at least one request";
    return out;
  }
  for (const auto& req : requests) {
    if (req.rows <= 0 || req.context_length < 0) {
      PricedTime out;
      out.missing = "unmeasured scope: fused request needs positive rows and non-negative context";
      return out;
    }
  }
  const WorkKey key = make_work_key(BatchKind::fused_decode, requests);
  return price_detailed(baked, plan, key, pricer, moves, rules, false).total;
}

}  // namespace flyx::plan
