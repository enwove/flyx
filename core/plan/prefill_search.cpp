// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The prompt's own layout: the residency solver over the shapes, in the order they were ranked, and the few checks of
// what the ranking cannot see.
#include <algorithm>
#include <climits>
#include <string>
#include <utility>

#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/plan_contents.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/request_walk.h"

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

ShapeInputs& PrefillSearch::inputs(int rows, ManifestOrder order, int sub_rows, int pass_rows) {
  const ShapeKey key{rows, int(order), sub_rows, pass_rows};
  if (const auto it = inputs_.find(key); it != inputs_.end()) return it->second;
  ShapeInputs in;
  in.request = t_.manifest_request(rows, order, sub_rows, pass_rows);
  in.manifest = order == ManifestOrder::pass_by_pass && rows == pass_rows && !sub_rows
                    ? t_.manifest_for(in.request, rows == 1 ? 2 : 3)
                    : std::make_shared<const ResourceManifest>(t_.req.build_manifest(in.request));
  return inputs_.emplace(key, std::move(in)).first->second;
}

ShapeInputs& PrefillSearch::inputs(const HandPlanShape& shape) {
  const ShapeWidths w(shape, shape.rows);
  return inputs(shape.rows, shape.order, w.sub, w.pass);
}

ResidencySolverInput PrefillSearch::solver_input(int min_rows, int max_rows) {
  const PlanRequest& req = t_.req;
  const RuntimeStateSnapshot& st = req.state;
  const PrefillSearchPolicy& policy = req.prefill_policy;
  ResidencySolverInput in;
  in.shape.rows = t_.rows;
  in.budgets = st.budgets;
  in.min_shape_rows = min_rows;
  in.max_shape_rows = max_rows;
  in.candidate_pull_ahead = policy.candidate_pull_ahead.empty() ? std::vector<int>{1} : policy.candidate_pull_ahead;
  in.candidate_stage_ahead = policy.candidate_stage_ahead.empty() ? std::vector<int>{2} : policy.candidate_stage_ahead;
  in.certify_small_domain = !t_.automatic();
  in.max_walks = policy.max_walks;
  in.plan_name = "unified-" + std::to_string(t_.rows);
  in.model_name = req.model_name;
  in.stream_arena_kind_mask = st.active_classes_mask;
  in.include_lent_in_arena = st.include_lent_in_arena;
  in.stage_ring_floor_bytes = st.stage_ring_floor_bytes;
  in.held_granule_bytes = held_granule_of(st);
  in.pack_resident_weights_in_pool = true;
  in.emit_hand_plan_json = false;
  in.decode_held_peak_bytes = t_.home.held_peak_bytes;
  in.single_copy_experts = st.single_copy_experts;
  in.budget_for_shape = t_.budget_callback;

  // Every candidate pays its move from the bound layout before it is compared, and objects that come from different
  // places are kept in classes of their own.
  in.price_move_in = true;
  in.build_move_in_source_mask = [this](const ResourceManifest& m) { return t_.moves.codes(m); };
  in.build_move_in_outside = [this](const ResourceManifest& m) { return t_.moves.outside(m); };

  // A shape's manifest, prices and rates do not change with the depths tried on it.
  in.shared_manifest = [this](const HandPlanShape& shape) { return inputs(shape).manifest; };
  in.build_prefill_pricing = [this](const HandPlanShape& shape, const ResourceManifest&) {
    ShapeInputs& s = inputs(shape);
    if (!s.pricing || !t_.automatic()) {
      std::string err;
      s.pricing = t_.pricer.make(shape, s.manifest, &s.request, &err);
    }
    return s.pricing;
  };
  in.build_speeds = [this](const ResourceManifest& m, const HandPlanShape& shape, PrefillStepSpeeds* out,
                           std::string* err) {
    std::optional<PrefillStepSpeeds>& speeds = inputs(shape).speeds;
    if (speeds) {
      *out = *speeds;
      return true;
    }
    StepWorkEstimateFn work;
    if (t_.req.estimate_step_work)
      work = [&](int step, int rows, int64_t position) { return t_.req.estimate_step_work(m, step, rows, position); };
    if (!build_step_speeds_from_hardware(m, *t_.req.speeds, work, out, err)) return false;
    speeds = *out;
    return true;
  };

  // Where the decode keeps weights: those it reads in place stay pinned, its residents are what the prompt leaves.
  KeySet pins;
  t_.home.update_pinned_reads(pins);
  in.build_pinned_in_other_phase_mask = [pins = std::move(pins)](const ResourceManifest& m) {
    return build_key_mask(m, pins);
  };
  if (!t_.home.resident_keys.empty())
    in.build_decode_resident_mask = [this](const ResourceManifest& m) {
      return build_key_mask(m, t_.home.resident_keys);
    };
  if (st.weight_tiers_fixed())
    in.build_fixed_host_pageable_mask = [this](const ResourceManifest& m) {
      return build_object_mask(m, [this](const ResourceObject& o) {
        return is_weight_object_kind(o.kind) && t_.req.state.pageable_weight(object_key_of(o));
      });
    };
  if (!st.session_resident_keys.empty())
    in.build_must_be_resident_mask = [this](const ResourceManifest& m) {
      return build_key_mask(m, t_.req.state.session_resident_keys);
    };
  return in;
}

ResidencySolverResult PrefillSearch::run(ResidencySolverInput& in, size_t max_walks) {
  in.max_walks = max_walks;
  ResidencySolverResult r = solve_prefill_residency(in);
  if (auto* trace = t_.req.evaluated_shapes)
    trace->insert(trace->end(), r.evaluated_shapes.begin(), r.evaluated_shapes.end());
  walks_ += r.walks_evaluated;
  return r;
}

bool PrefillSearch::out_of_walks() const {
  const size_t most = t_.req.prefill_policy.max_walks;
  return most && walks_ >= most;
}

size_t PrefillSearch::walks_left() const {
  const size_t most = t_.req.prefill_policy.max_walks;
  return most ? most - walks_ : 0;  // 0: any
}

void PrefillSearch::solve_in_order(ResidencySolverInput& in, const std::vector<HandPlanShape>& shapes) {
  // Where the host tiers are fixed, only a narrower kernel (a smaller workspace, so more weights on the device) can
  // need less pinned memory than a shape refused for it; and after two of those the decode layout is what is left.
  constexpr int kNarrowerTries = 2;
  const bool tiers_fixed = t_.req.state.weight_tiers_fixed();
  int refused_width = INT_MAX, narrower_tries = 0;
  for (size_t i = 0; i < shapes.size(); ++i) {
    const int width = ShapeWidths(shapes[i], t_.rows).kernel;
    if (t_.automatic() && tiers_fixed && refused_width < INT_MAX) {
      if (width >= refused_width) continue;
      if (narrower_tries >= kNarrowerTries) return;
      ++narrower_tries;
    }
    if (out_of_walks()) {
      truncated_ = true;
      return;
    }
    // Only a caller's own shapes are solved as one domain, for the best quote of them all.
    in.candidate_shapes = t_.automatic() ? std::vector<HandPlanShape>{shapes[i]} : shapes;
    best_ = run(in, walks_left());
    truncated_ = best_.budget_exhausted;
    if (best_.ok) won_ = i;
    if (best_.ok || truncated_ || !t_.automatic()) return;
    if (best_.fail_kind == ResidencyFailKind::pinned && tiers_fixed) refused_width = std::min(refused_width, width);
  }
}

bool PrefillSearch::may_weigh() const {
  return t_.automatic() && best_.ok && !truncated_ && won_ != SIZE_MAX && best_.prefill_quote &&
         best_.prefill_quote->feasible;
}

// Quotes the first shape after the winner that `fits` takes, and keeps the better of the two.
template <class Fits>
void PrefillSearch::weigh_first_after(ResidencySolverInput& in, const std::vector<HandPlanShape>& shapes,
                                      const Fits& fits) {
  const auto it = std::find_if(shapes.begin() + std::ptrdiff_t(won_) + 1, shapes.end(), fits);
  if (it == shapes.end() || out_of_walks()) return;
  in.candidate_shapes = {*it};
  ResidencySolverResult other = run(in, walks_left());
  if (other.ok && !other.budget_exhausted && other.prefill_quote && other.prefill_quote->feasible &&
      better_keys(other.prefill_quote->keys, best_.prefill_quote->keys))
    best_ = std::move(other);
}

// One look at the depth the uncovered transfer time asks for, within what every pass allows and as many walks as were
// spent already.  Not at load: no pass waits then, and a deeper ring beside the first decode pool would take the
// sessions' room.
void PrefillSearch::weigh_deeper_pulls(ResidencySolverInput& in) {
  if (t_.req.state.weights_on_disk || !(t_.req.prefill_policy == PrefillSearchPolicy{}) || !t_.automatic() ||
      !best_.ok || !(best_.prefill_quote->exposed_transfer_ms > 0.0) || walks_ == 0)
    return;
  const HandPlanShape shape = best_.hand_plan.shape;
  const ResourceManifest& m = *inputs(shape).manifest;
  PrefillStepSpeeds speeds;
  std::string err;
  if (!in.build_speeds(m, shape, &speeds, &err)) return;
  // The replay sees the hosted fetches where the quote places them, on the manifest's own reader steps at the quote's
  // rate.  It only proposes: what it proposes is quoted like every other.
  const HostedFetchAttribution hosted =
      attribute_hosted_fetch(m, request_kv_geometry(t_.req).get(), /*pos=*/0, /*rows=*/0);
  if (hosted.placement == HostedFetchPlacement::steps) {
    speeds.hosted_read_bytes = hosted.step_bytes;
    speeds.hosted_read_bytes_per_ms = t_.req.speeds->pcie_h2d_bytes_per_ms;
  }
  const std::optional<DeeperDepthProposal> deeper = propose_deeper_prefill_depth(
      m, best_.walk_plan, best_.walk_result, speeds, best_.prefill_quote->pull_ahead_limit);
  if (!deeper) return;

  in.candidate_shapes = {shape};
  in.candidate_pull_ahead = {deeper->pull_ahead};
  in.candidate_stage_ahead = {deeper->stage_ahead};
  ResidencySolverResult deep = run(in, walks_);
  probe_ = {deeper->pull_ahead, deeper->stage_ahead, deep.walks_evaluated, deep.budget_exhausted, false};
  if (!deep.ok || !deep.prefill_quote || !deep.prefill_quote->feasible) return;
  probe_.won = deep.prefill_quote->pass_ms <= best_.prefill_quote->pass_ms &&
               better_keys(deep.prefill_quote->keys, best_.prefill_quote->keys);
  if (probe_.won) best_ = std::move(deep);
}

ResidencySolverResult PrefillSearch::solve(const std::vector<HandPlanShape>& shapes, int min_rows, int max_rows) {
  if (shapes.empty()) best_.error = "UnifiedPlanner::plan: no candidate shape has a budget";
  ResidencySolverInput in = solver_input(min_rows, max_rows);
  solve_in_order(in, shapes);

  // The ranking only estimates what spills: a winner that needs a stage ring or pageable copies may pay more than it
  // thought, and a narrower kernel leaves more weights on the device.
  const auto kernel = [this](const HandPlanShape& shape) { return ShapeWidths(shape, t_.rows).kernel; };
  if (may_weigh() && (best_.prefill_quote->stage_ring_bytes > 0 || best_.prefill_quote->pageable_bytes > 0))
    weigh_first_after(in, shapes, [&, width = kernel(shapes[won_])](const HandPlanShape& shape) {
      return kernel(shape) < width;
    });
  // Nor does it see what else runs once a sub-pass (reads in place of cold weights, a drafter's context): only a quote
  // walks those, so a layer-major winner meets the first pass-major shape after it.
  const auto layer_major = [this](const HandPlanShape& shape) { return ShapeWidths(shape, t_.rows).layer_major(); };
  if (may_weigh() && layer_major(best_.hand_plan.shape))
    weigh_first_after(in, shapes, [&](const HandPlanShape& shape) { return !layer_major(shape); });

  // A winner is priced by its quote over the work's passes, never by its one walk: without one it is refused.
  if (best_.ok && (!best_.prefill_quote || !best_.prefill_quote->feasible)) {
    best_.ok = false;
    best_.fail_kind = ResidencyFailKind::other;
    best_.error = "UnifiedPlanner::plan: the solved plan has no feasible quote over its passes";
    best_.exact = false;
  }
  weigh_deeper_pulls(in);
  return std::move(best_);
}

void PrefillSearch::stamp_stats(UnifiedPlan* plan, bool exact) const {
  plan->prefill_solver_walks_evaluated = walks_;
  plan->prefill_solver_budget_exhausted = truncated_;
  plan->prefill_solver_exact = exact;
  plan->prefill_depth_probe_pull = probe_.pull;
  plan->prefill_depth_probe_stage = probe_.stage;
  plan->prefill_depth_probe_walks = probe_.walks;
  plan->prefill_depth_probe_truncated = probe_.truncated;
  plan->prefill_depth_probe_won = probe_.won;
}

}  // namespace flyx::plan
