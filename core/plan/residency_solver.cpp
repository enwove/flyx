// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency_solver.h"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <sstream>
#include <utility>

#include "core/plan/prefill_pricing.h"
#include "core/plan/shape_search.h"

namespace flyx::plan {
namespace {

using interfaces::ManifestOrder;
using interfaces::ResourceManifest;

using ManifestPtr = std::shared_ptr<const ResourceManifest>;
using PricingPtr = std::shared_ptr<const PrefillPricing>;

const char* const kSolver = "solve_prefill_residency: ";

// input.build_prefill_pricing for one shape.  nullptr, a throw or a pricing that is not ok() refuses the shape with
// `why`, never a fallback to the one-walk rule.
PricingPtr build_pricing(const ResidencySolverInput& input, const HandPlanShape& shape, const ResourceManifest& m,
                         std::string* why) {
  PricingPtr pricing;
  *why = "prefill pricing: the pricing callback ";
  try {
    pricing = input.build_prefill_pricing(shape, m);
  } catch (const std::exception& e) {
    *why += std::string("threw: ") + e.what();
    return nullptr;
  } catch (...) {
    *why += "threw";
    return nullptr;
  }
  if (!pricing) {
    *why += "answered nothing";
  } else if (!pricing->ok()) {
    *why = "prefill pricing: " + pricing->error();
    pricing.reset();
  }
  return pricing;
}

// What solved shapes are compared by: the quote's keys, else the one walk's.
PrefillQuoteKeys result_keys(const ResidencySolverResult& r) {
  return r.prefill_quote ? r.prefill_quote->keys : keys_of(r.timing, r.walk_result);
}

// Writes the solved plan as a plan file (hand_plan, plan_json).  export_hand_plan reads the text back once: a decision
// no file can state, or text that reads back as another plan, fails the solve instead of exporting a file whose
// meaning differs from it.
void write_hand_plan(const ResourceManifest& m, const ResidencySolverInput& input, ResidencySolverResult* out) {
  const auto mib = [](uint64_t bytes) { return double(bytes) / double(1ull << 20); };
  std::ostringstream text;
  text << "Solved by " << out->search_method << ": held VRAM " << mib(out->held_vram_bytes) << " MiB, pinned peak "
       << mib(out->pinned_peak_bytes) << " MiB, private host RAM " << mib(out->private_host_ram_bytes)
       << " MiB, priced pass " << out->timing.pass_ms << " ms, decode_copy " << out->timing.decode_copy_back_ms
       << " ms, kv_reload " << out->timing.kv_reload_ms << " ms, trans_vmm " << out->timing.transition_vmm_ms
       << " ms, TTFT " << out->timing.ttft_ms << " ms";
  const HandPlanShape shape = out->hand_plan.shape;
  std::string why;
  if (export_hand_plan(m, out->walk_plan, shape, input.plan_name, input.model_name, text.str(), &out->hand_plan,
                       &out->plan_json, &why)) {
    return;
  }
  out->ok = false;
  out->fail_kind = ResidencyFailKind::other;
  out->error = std::string(kSolver) + "the solved plan cannot be written as a plan file: " + why;
  out->plan_json.clear();
}

// input.shape over input.manifest.
ResidencySolverResult solve_given_shape(const ResidencySolverInput& input, PrefillWalkBudget* budget) {
  PricingPtr pricing;
  // A null or refused manifest is the search's to refuse, before the callback sees it.
  if (input.build_prefill_pricing && input.manifest && input.manifest->refusal.empty()) {
    std::string why;
    pricing = build_pricing(input, input.shape, *input.manifest, &why);
    if (!pricing) {
      ResidencySolverResult refused;
      refused.fail_kind = ResidencyFailKind::other;
      refused.error = kSolver + why;
      return refused;
    }
  }
  ResidencySolverResult out = search_shape(input, pricing.get(), budget);
  if (out.ok && input.emit_hand_plan_json) write_hand_plan(*input.manifest, input, &out);
  return out;
}

// The rows a pass of this shape runs at once.
int rows_at_once(const HandPlanShape& shape) {
  const int pass = shape.pass_rows > 0 ? std::min(shape.pass_rows, shape.rows) : shape.rows;
  const bool sliced = shape.order == ManifestOrder::layer_by_layer && shape.sub_rows > 0;
  return sliced ? std::min(shape.sub_rows, pass) : pass;
}

// `input` for one shape of a joint search: its own manifest, budgets, speeds and masks, and no callbacks.  Everything
// else is the caller's.
ResidencySolverInput shape_input(const ResidencySolverInput& input, const HandPlanShape& shape,
                                 const ResourceManifest& m, const PrefillBudgets& budgets, PrefillStepSpeeds speeds) {
  const auto mask = [&](const OtherPhaseMaskFn& get) { return get ? get(m) : std::vector<uint8_t>{}; };
  ResidencySolverInput sub = input;
  sub.manifest = &m;
  sub.shape = shape;
  sub.budgets = budgets;
  sub.speeds = std::move(speeds);
  sub.moves_off_device_in_other_phase = mask(input.build_other_phase_mask);
  sub.pinned_in_other_phase = mask(input.build_pinned_in_other_phase_mask);
  sub.decode_resident_in_other_phase = mask(input.build_decode_resident_mask);
  sub.fixed_host_pageable = mask(input.build_fixed_host_pageable_mask);
  sub.must_be_resident = mask(input.build_must_be_resident_mask);
  sub.move_in_source = mask(input.build_move_in_source_mask);
  if (input.build_move_in_outside) sub.move_in_outside = input.build_move_in_outside(m);
  sub.build_manifest = {};
  sub.shared_manifest = {};
  sub.build_speeds = {};
  sub.build_other_phase_mask = {};
  sub.build_pinned_in_other_phase_mask = {};
  sub.build_decode_resident_mask = {};
  sub.build_fixed_host_pageable_mask = {};
  sub.build_must_be_resident_mask = {};
  sub.build_move_in_source_mask = {};
  sub.build_move_in_outside = {};
  sub.budget_for_shape = {};
  sub.build_prefill_pricing = {};
  sub.candidate_shapes.clear();
  sub.emit_hand_plan_json = false;  // the winner's plan file is written once, after the search
  return sub;
}

ShapeCandidateSummary summarize(const HandPlanShape& shape, const ResidencySolverResult& r) {
  ShapeCandidateSummary s;
  s.shape = shape;
  s.walks_evaluated = r.walks_evaluated;
  s.budget_exhausted = r.budget_exhausted;
  if (!r.ok) {
    s.fail_kind = r.fail_kind;
    s.error = r.error;
    return s;
  }
  const PrefillQuote* quote = r.prefill_quote.get();
  s.feasible = true;
  s.total_ms = r.timing.total_ms;
  s.pass_ms = r.timing.pass_ms;
  s.decode_copy_back_ms = r.timing.decode_copy_back_ms;
  s.kv_reload_ms = r.timing.kv_reload_ms;
  s.transition_vmm_ms = r.timing.transition_vmm_ms;
  s.move_in_ms = r.timing.move_in.ms;
  s.compute_ms = r.timing.compute_total_ms;
  s.exposed_transfer_ms = r.timing.exposed_transfer_total_ms;
  s.vmm_pass_ms = r.timing.vmm_pass_total_ms;
  s.held_vram_bytes = r.held_vram_bytes;
  s.resident_weight_bytes = r.resident_weight_bytes;
  s.resident_weight_objects = r.resident_weight_objects;
  s.pinned_peak_bytes = r.pinned_peak_bytes;
  s.pageable_bytes = quote ? quote->pageable_bytes : r.walk_result.pageable_bytes;
  s.private_host_ram_bytes = r.private_host_ram_bytes;
  s.h2d_total_bytes = quote ? quote->h2d_bytes : r.walk_result.h2d_total;
  s.d2h_total_bytes = quote ? quote->d2h_bytes : r.walk_result.d2h_total;
  s.stage_bytes_total = r.timing.stage_bytes_total;
  s.pull_ahead = r.walk_plan.pull_ahead;
  s.stage_ahead = r.walk_plan.stage_ahead;
  s.held_row_result_objects = r.held_row_result_objects;
  s.spilled_row_result_objects = r.spilled_row_result_objects;
  s.row_result_pinned_peak_bytes = r.row_result_pinned_peak_bytes;
  return s;
}

// The best of several shapes, each solved on its own under one walk budget.
class JointSearch {
 public:
  JointSearch(const ResidencySolverInput& input, PrefillWalkBudget* budget) : input_(input), budget_(*budget) {}

  ResidencySolverResult run() {
    const std::vector<HandPlanShape> offered =
        input_.candidate_shapes.empty()
            ? default_candidate_shapes(input_.shape.rows, input_.min_shape_rows, input_.max_shape_rows)
            : input_.candidate_shapes;
    for (const HandPlanShape& shape : offered) {
      if (input_.max_shape_rows <= 0 || rows_at_once(shape) <= input_.max_shape_rows) solve(shape);
    }
    if (summaries_.empty()) {
      best_.error = kSolver + (offered.empty() ? std::string("no candidate shapes to evaluate")
                                               : "every candidate shape steps more than " +
                                                     std::to_string(input_.max_shape_rows) +
                                                     " rows at once, the most a step may take");
      return std::move(best_);
    }
    best_.walks_evaluated = walks_;
    best_.budget_exhausted = budget_.exhausted;
    best_.exact = every_shape_exact_ && !budget_.exhausted;
    if (!best_.ok) {
      report_failure();
    } else if (input_.emit_hand_plan_json) {
      // Its shape's manifest again: the build is deterministic, and the read-back refuses any other.
      write_hand_plan(*manifest_for(best_.hand_plan.shape), input_, &best_);
    }
    best_.evaluated_shapes = std::move(summaries_);
    return std::move(best_);
  }

 private:
  ManifestPtr manifest_for(const HandPlanShape& shape) const {
    if (input_.shared_manifest) {
      if (ManifestPtr shared = input_.shared_manifest(shape)) return shared;
    }
    return std::make_shared<const ResourceManifest>(input_.build_manifest ? input_.build_manifest(shape)
                                                                          : ResourceManifest{});
  }

  // A shape that could not be budgeted, built or priced: its part of the domain stays unsearched, so nothing the
  // others find proves that no plan fits.
  void skip(const HandPlanShape& shape, std::string why, ResidencyFailKind kind) {
    ShapeCandidateSummary s;
    s.shape = shape;
    s.fail_kind = kind;
    s.budget_exhausted = budget_.exhausted;
    s.error = std::move(why);
    summaries_.push_back(std::move(s));
    every_shape_exact_ = false;
  }

  void solve(const HandPlanShape& shape) {
    if (budget_.exhausted) {
      const std::string why = "walk budget exhausted before this shape was searched (max_walks=" +
                              std::to_string(budget_.max_walks) + ")";
      if (last_error_.empty()) last_error_ = why;  // a solved shape's refusal says more
      return skip(shape, why, ResidencyFailKind::other);
    }
    // The callback's nullopt makes this shape unavailable; input.budgets never stands in for it.
    const std::optional<PrefillBudgets> budgets =
        input_.budget_for_shape ? input_.budget_for_shape(shape) : std::optional<PrefillBudgets>(input_.budgets);
    if (!budgets) {
      if (last_error_.empty()) last_error_ = "no budget for this shape";
      return skip(shape, "no budget for this shape", ResidencyFailKind::other);
    }
    const auto refuse = [&](const std::string& why, ResidencyFailKind kind) {
      last_error_ = why;
      skip(shape, why, kind);
    };
    const ManifestPtr manifest = manifest_for(shape);
    if (!manifest->refusal.empty()) {
      return refuse("manifest refused: " + manifest->refusal, ResidencyFailKind::other);
    }
    if (manifest->steps.empty()) return refuse("empty manifest", ResidencyFailKind::none);
    PrefillStepSpeeds speeds;
    std::string why;
    if (!input_.build_speeds(*manifest, shape, &speeds, &why)) {
      return refuse(why.empty() ? "speed extraction failed" : why, ResidencyFailKind::none);
    }
    const ResidencySolverInput sub = shape_input(input_, shape, *manifest, *budgets, std::move(speeds));
    PricingPtr pricing;  // lent the manifest, so it goes when this shape is solved
    if (input_.build_prefill_pricing) {
      pricing = build_pricing(input_, shape, *manifest, &why);
      if (!pricing) return refuse(why, ResidencyFailKind::other);
    }

    ResidencySolverResult r = search_shape(sub, pricing.get(), &budget_);
    walks_ += r.walks_evaluated;
    every_shape_exact_ = every_shape_exact_ && r.exact;
    summaries_.push_back(summarize(shape, r));
    if (!r.ok) last_error_ = r.error;
    else if (!best_.ok || better_keys(result_keys(r), result_keys(best_))) best_ = std::move(r);
  }

  void report_failure() {
    best_.fail_kind = ResidencyFailKind::other;
    for (const ResidencyFailKind kind : {ResidencyFailKind::pinned, ResidencyFailKind::ram, ResidencyFailKind::vram}) {
      if (std::all_of(summaries_.begin(), summaries_.end(),
                      [&](const ShapeCandidateSummary& s) { return s.fail_kind == kind; })) {
        best_.fail_kind = kind;
      }
    }
    best_.error = kSolver;
    best_.error += every_shape_exact_
                       ? "no candidate shape fits budgets ("
                       : "no feasible plan found for any candidate shape (a shape was not budgeted, built or priced, "
                         "or its search was restricted: not a proof that none fits) (";
    best_.error += last_error_ + ")";
    if (budget_.exhausted) {
      best_.error += " walk budget exhausted at " + std::to_string(budget_.walks_used) + " walks (max_walks=" +
                     std::to_string(budget_.max_walks) + ")";
    }
  }

  const ResidencySolverInput& input_;
  PrefillWalkBudget& budget_;
  ResidencySolverResult best_;
  std::vector<ShapeCandidateSummary> summaries_;
  std::string last_error_;
  size_t walks_ = 0;
  bool every_shape_exact_ = true;
};

}  // namespace

ResidencySolverResult solve_prefill_residency(const ResidencySolverInput& input) {
  // One budget for the whole solve: every shape, depth and repair charges its walks to it.
  PrefillWalkBudget budget;
  budget.max_walks = input.max_walks;
  const bool joint = (input.shared_manifest || input.build_manifest) && input.build_speeds;
  return joint ? JointSearch(input, &budget).run() : solve_given_shape(input, &budget);
}

}  // namespace flyx::plan
