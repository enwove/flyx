// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A plan file's prompt plan (--resource-plan-file): its shape and rules as given, refused where they do not fit.
#include "core/plan/hand_plan.h"
#include "core/plan/plan_contents.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/request_walk.h"
#include "core/plan/walk_projection.h"

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ResourceManifest;

UnifiedPlan plan_by_hand(const PrefillTask& t) {
  const auto refuse = [](std::string why) {
    UnifiedPlan refused;
    refused.error = std::move(why);
    return refused;
  };
  const HandPlan& hand = *t.req.hand_plan_override;
  const ShapeWidths w(hand.shape, t.rows);
  const ManifestRequest request = t.manifest_request(w.pass, hand.shape.order, w.sub, w.pass);
  const auto manifest = std::make_shared<const ResourceManifest>(t.req.build_manifest(request));
  if (manifest->objects.empty())
    return refuse(manifest->refusal.empty()
                      ? "UnifiedPlanner::plan: empty manifest for hand plan"
                      : "UnifiedPlanner::plan: hand plan manifest refused: " + manifest->refusal);
  WalkPlan wp = floor_plan(*manifest);
  std::string why;
  if (!build_hand_plan_walk(hand, *manifest, &wp, &why)) return refuse(why);
  KeySet decode_pins;
  t.home.update_pinned_reads(decode_pins);
  apply_pinned_object_keys(*manifest, decode_pins, &wp);

  // It names its shape: one without a budget is refused, never fitted against the global budgets.
  const std::optional<PrefillBudgets> budgets = t.budgets_of(hand.shape);
  if (!budgets)
    return refuse("UnifiedPlanner::plan: the hand plan's shape (rows=" + std::to_string(hand.shape.rows) +
                  " pass_rows=" + std::to_string(hand.shape.pass_rows) +
                  " sub_rows=" + std::to_string(hand.shape.sub_rows) +
                  (hand.shape.order == ManifestOrder::layer_by_layer ? " layer_by_layer" : " pass_by_pass") +
                  ") has no budget");
  WalkResult walked = walk(*manifest, wp, state_walk_options(t.req.state, 0, budgets->carried_prefill_bytes));
  if (!walked.valid) return refuse(walked.error ? walked.error : "hand plan walk failed");
  if (!check_hand_plan_fit(walked, *manifest, *budgets, &why)) return refuse(why);

  // With its manifest and request, so the first pass binds on it (no rebuild).  Its walk was not made under the pass's
  // contract (pass_walk_options), so none is stamped and the bind walks the pass itself.
  UnifiedPlan plan = finalize_prefill_plan({t.rows, hand.shape.order, w.sub, w.pass}, manifest, request, std::move(wp),
                                           std::move(walked), t.req.state.active_classes_mask, /*heat=*/nullptr);
  plan.hand_plan = hand;
  plan.manual_origin = true;  // before its quote below, so that pricing and bind agree
  // Its price and every pass's fit come from its quote over the passes the work runs, at the work's own rows (the plan
  // file's rows only name its shape): the rules replayed on each pass manifest as the bind replays them, each pass
  // against its own shape's budgets, the move from the bound layout and the return home once each.
  const PrefillQuote quote = t.pricer.quote(plan, manifest, &request);
  if (!quote.feasible)
    return refuse("UnifiedPlanner::plan: the hand plan does not fit its passes: " + quote.error);
  apply_prefill_quote(&plan, quote);
  return plan;
}

}  // namespace flyx::plan
