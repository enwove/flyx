// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/shape_search.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/manifest_objects.h"
#include "core/plan/residency_allocation.h"
#include "core/plan/residency_candidate.h"
#include "core/plan/row_holds.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {
namespace {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;

constexpr double kMsEps = 1e-9;

struct Refusal {
  std::string why;
  ResidencyFailKind kind = ResidencyFailKind::none;
};

// Why nothing can be walked for this input.  No refusal proves that no plan fits.
std::optional<Refusal> check_input(const ResidencySolverInput& in) {
  if (!in.manifest) return Refusal{"null manifest"};
  const ResourceManifest& m = *in.manifest;
  // A refused manifest is not read, whatever it carries.
  if (!m.refusal.empty()) return Refusal{"manifest refused: " + m.refusal, ResidencyFailKind::other};
  if (m.steps.empty()) return Refusal{"manifest has no steps"};
  if (in.speeds.step_compute_ms.size() != m.steps.size()) {
    return Refusal{"step_compute_ms size does not match manifest steps"};
  }
  // Every per-object vector is indexed by ResourceObject::id.
  for (size_t i = 0; i < m.objects.size(); ++i) {
    if (m.objects[i].id != int(i)) {
      return Refusal{"manifest object " + std::to_string(i) + " has id " + std::to_string(m.objects[i].id) +
                     "; object ids must equal their index"};
    }
  }
  // A mask of the wrong length would silently drop a constraint or merge objects that differ.
  const std::pair<const char*, const std::vector<uint8_t>*> masks[] = {
      {"moves_off_device_in_other_phase", &in.moves_off_device_in_other_phase},
      {"pinned_in_other_phase", &in.pinned_in_other_phase},
      {"decode_resident_in_other_phase", &in.decode_resident_in_other_phase},
      {"fixed_host_pageable", &in.fixed_host_pageable},
      {"must_be_resident", &in.must_be_resident},
      {"move_in_source", &in.move_in_source},
  };
  for (const auto& [name, mask] : masks) {
    if (!mask->empty() && mask->size() != m.objects.size()) {
      return Refusal{std::string(name) + " size does not match manifest objects"};
    }
  }
  return std::nullopt;
}

struct RingDepths {
  std::vector<int> pull;
  std::vector<int> stage;  // 0 = the pull depth
};

void push_new(std::vector<int>* values, int v) {
  if (std::find(values->begin(), values->end(), v) == values->end()) values->push_back(v);
}

int step_limit(const ResourceManifest& m) { return std::max(1, int(m.steps.size())); }

// The deepest pull_ahead every manifest of the shape admits: the bound load_plan and start_pass enforce pass by pass,
// so a narrow tail with fewer steps lowers it for the whole search.
int pull_limit(const ResourceManifest& m, const PrefillPricing* pricing) {
  return pricing ? std::min(step_limit(m), pricing->max_pull_ahead()) : step_limit(m);
}

std::string no_legal_depth(const char* name, const std::vector<int>& asked, const std::string& reason) {
  std::string out = std::string(name) + " candidates {";
  for (size_t i = 0; i < asked.size(); ++i) out += (i > 0 ? ", " : "") + std::to_string(asked[i]);
  return out + "} " + reason + ": no explicit depth is legal and none is substituted";
}

std::string past_pull_limit(const ResourceManifest& m, const PrefillPricing* pricing) {
  std::string why = "are all outside [1, " + std::to_string(pull_limit(m, pricing)) + "] (source manifest: " +
                    std::to_string(m.steps.size()) + " steps";
  if (pricing && pricing->passes() > 0) {
    int tightest = 0;
    for (int k = 1; k < pricing->passes(); ++k) {
      if (step_limit(*pricing->manifest(k)) < step_limit(*pricing->manifest(tightest))) tightest = k;
    }
    const PrefillPass& pass = pricing->pass(tightest);
    why += "; pass " + std::to_string(pass.index) + " [" + std::to_string(pass.pos) + ", " +
           std::to_string(pass.end()) + "): " + std::to_string(pricing->manifest(tightest)->steps.size()) + " steps";
  }
  return why + ")";
}

// The depths to search, each once in the order first asked for: those asked for that are legal, else 1 and 2 where
// legal.  An explicit list with none legal is refused, never replaced by a depth nobody asked for.
std::optional<Refusal> legal_depths(const ResidencySolverInput& in, const PrefillPricing* pricing, RingDepths* out) {
  const std::vector<int> defaults = {1, 2};
  const int limit = pull_limit(*in.manifest, pricing);
  for (const int pull : in.candidate_pull_ahead.empty() ? defaults : in.candidate_pull_ahead) {
    if (pull >= 1 && pull <= limit) push_new(&out->pull, pull);
  }
  if (out->pull.empty()) {
    return Refusal{no_legal_depth("pull_ahead", in.candidate_pull_ahead, past_pull_limit(*in.manifest, pricing)),
                   ResidencyFailKind::other};
  }
  for (const int stage : in.candidate_stage_ahead.empty() ? defaults : in.candidate_stage_ahead) {
    if (stage >= 0) push_new(&out->stage, stage);
  }
  if (out->stage.empty()) {
    return Refusal{no_legal_depth("stage_ahead", in.candidate_stage_ahead, "are all negative (0 = pull_ahead)"),
                   ResidencyFailKind::other};
  }
  return std::nullopt;
}

WalkOptions own_walk_options(const ResidencySolverInput& in) {
  WalkOptions o;
  o.vmm = in.speeds.vmm;
  o.stream_arena_kind_mask = in.stream_arena_kind_mask;
  o.include_lent_in_arena = in.include_lent_in_arena;
  o.pack_resident_weights_in_pool = in.pack_resident_weights_in_pool;
  o.held_granule_bytes = in.held_granule_bytes;
  o.stage_bw_bytes_per_ms = in.speeds.stage_bytes_per_ms;
  o.carried_prefill_bytes = in.budgets.carried_prefill_bytes;
  o.stage_ring_floor_bytes = in.stage_ring_floor_bytes;
  return o;
}

int streamed_peak_step(const WalkResult& walk) {
  const auto bytes = [](const StepWalk& s) { return s.streamed_bytes + s.prefetch_bytes + s.workspace_bytes; };
  const auto peak = std::max_element(walk.steps.begin(), walk.steps.end(), [&](const StepWalk& a, const StepWalk& b) {
    return bytes(a) < bytes(b);
  });
  return int(peak - walk.steps.begin());
}

double execution_ms(const EvaluatedPlan& ev) { return ev.quote ? ev.quote->pass_ms : ev.timing.pass_ms; }

class ShapeSearch {
 public:
  ShapeSearch(const ResidencySolverInput& in, const PrefillPricing* pricing, PrefillWalkBudget* budget)
      : in_(in), m_(*in.manifest), pricing_(pricing), budget_(*budget), index_(m_), uses_(index_.timeline()) {
    for (const auto& o : m_.objects) {
      if (!is_weight_object_kind(o.kind) || o.bytes == 0 || uses_[size_t(o.id)].pulls.empty()) continue;
      if (!permanent(size_t(o.id))) weights_.push_back(o.id);
    }
    if (in.optimize_row_result_hold) rows_ = row_hold_candidates(m_);
    certify_ = in.certify_small_domain && small_domain();
    if (certify_) {
      std::stable_sort(weights_.begin(), weights_.end(), [&](int a, int b) {
        return uses_[size_t(a)].pulls.front() < uses_[size_t(b)].pulls.front();
      });
    }
    pricer_.options = pricing ? pricing->walk_options() : own_walk_options(in);
    pricer_.budget = budget;
    pricer_.pricing = pricing;
    pricer_.source_timing = !pricing || !certify_;
    set_limits();
  }

  void run(const RingDepths& depths, ResidencySolverResult* out) {
    for (const int pull : depths.pull) {
      std::vector<int> stages;
      for (const int stage : depths.stage) push_new(&stages, stage > 0 ? stage : pull);
      for (const int stage : stages) {
        if (budget_.exhausted) break;  // a refused walk truncates every remaining depth too: the winner is kept
        if (certify_) try_every_subset(pull, stage);
        else accept(allocate(pull, stage));
      }
    }
    out->search_method = certify_ ? "exact_subsets" : "analytical";
    out->exact = certify_ && !unproven_ && !budget_.exhausted;
    if (best_) fill(out);
  }

  // Why no plan was found.  Only an exact search proves its domain empty.
  Refusal failure(const ResidencySolverResult& out, size_t walks) const {
    const std::string budgets =
        pricing_ ? "the budgets of every one of the work's " + std::to_string(pricing_->passes()) + " passes"
                 : std::string("the budgets");
    std::string what;
    if (budget_.exhausted) {
      what = "no feasible plan found before the walk budget was exhausted (max_walks=" +
             std::to_string(budget_.max_walks) + ", walks_evaluated=" + std::to_string(walks) +
             "; not a proof that none fits " + budgets + ")";
    } else if (out.exact) {
      what = "no feasible plan fits " + budgets +
             " in the searched domain (every resident member subset, row_result hold and candidate ring depth; host "
             "tiers, ownership and KV placement by policy)";
    } else {
      what = "no feasible plan found by " + out.search_method +
             " in its restricted domain (not a proof that none fits " + budgets + ")";
    }
    return {what + " (" + last_refusal_.why + ")", last_refusal_.kind};
  }

 private:
  bool permanent(size_t id) const { return !in_.must_be_resident.empty() && in_.must_be_resident[id] != 0; }

  // Whether every subset of the decisions may be walked, not only contiguous ones: adjacent experts coalesce, and arena
  // packing and FIFO stalls do not add up.
  bool small_domain() const {
    const size_t decisions = weights_.size() + rows_.size();
    const size_t walks_each = pricing_ && pricing_->passes() > 1 ? size_t(pricing_->passes()) + 1 : 1;
    return decisions <= 12 && (size_t(1) << decisions) <= 4096 / walks_each;
  }

  // The device room beside each step's workspace, over every pass, a narrower tail included: for all residents
  // together, and for K/V beside the larger of the permanent weights and the step's own.  The two can overlap; the
  // walk charges their union, the prefetch buffers and their packing.
  void set_limits() {
    uint64_t permanent_bytes = 0;
    for (const auto& o : m_.objects) {
      if (permanent(size_t(o.id)) && is_weight_object_kind(o.kind)) permanent_bytes += o.bytes;
    }
    for (int k = 0; k < passes(); ++k) {
      const PrefillBudgets& budgets = pricing_ ? pricing_->budgets(k) : in_.budgets;
      if (!budgets.device_bytes) continue;
      const ResourceManifest& pass = pricing_ ? *pricing_->manifest(k) : m_;
      for (const auto& step : pass.steps) {
        const uint64_t workspace = step.workspace_bytes() + budgets.carried_prefill_bytes;
        const uint64_t room = budgets.device_bytes - std::min(budgets.device_bytes, workspace);
        uint64_t read = 0;
        for (const auto& u : step.uses) {
          if (u.object < 0 || size_t(u.object) >= pass.objects.size()) continue;
          if (is_weight_object_kind(pass.objects[size_t(u.object)].kind)) read += u.bytes;
        }
        resident_limit_ = std::min(resident_limit_, room);
        pricer_.kv_limit = std::min(pricer_.kv_limit, room - std::min(room, std::max(permanent_bytes, read)));
      }
    }
  }

  int passes() const { return pricing_ ? pricing_->passes() : 1; }

  EvaluatedPlan evaluate(const ResidencyChoice& choice, FixedTiers fixed_tiers) const {
    return evaluate_residency(index_, weights_, choice, in_, pricer_, fixed_tiers);
  }

  ResidencyChoice nothing_kept(int pull, int stage) const {
    return {std::vector<uint8_t>(m_.objects.size()), std::vector<uint8_t>(m_.objects.size()), pull, stage};
  }

  void accept(EvaluatedPlan&& ev) {
    if (!ev.feasible) {
      last_refusal_ = refusal_of(ev);
    } else if (!best_ || better_measure(ev.measure, best_->measure)) {
      best_ = std::move(ev);
    }
  }

  Refusal refusal_of(const EvaluatedPlan& ev) const {
    if (ev.quote) return {ev.quote->error, ev.quote->fail_kind};
    ResidencyFailKind kind = ResidencyFailKind::other;
    if (!pricing_ && ev.walk.valid) {
      const CandidateMeasure& c = ev.measure;
      if (!c.device_fits) kind = ResidencyFailKind::vram;
      else if (!c.pinned_fits) kind = ResidencyFailKind::pinned;
      else if (!c.ram_fits) kind = ResidencyFailKind::ram;
    }
    return {ev.walk.error ? ev.walk.error : "outside budgets", kind};
  }

  // ---- A small domain: every subset of the weights and rows ----

  void try_every_subset(int pull, int stage) {
    const size_t decisions = weights_.size() + rows_.size();
    ResidencyChoice choice = nothing_kept(pull, stage);
    for (size_t mask = 0; mask < (size_t(1) << decisions) && !budget_.exhausted; ++mask) {
      size_t bit = decisions;
      uint64_t kept = 0;
      for (const int id : weights_) {
        choice.resident[size_t(id)] = uint8_t((mask >> --bit) & 1);
        if (choice.resident[size_t(id)]) kept += m_.objects[size_t(id)].bytes;
      }
      for (const RowHold& row : rows_) choice.hold[size_t(row.id)] = uint8_t((mask >> --bit) & 1);
      if (kept > subset_limit()) continue;
      EvaluatedPlan ev = evaluate(choice, FixedTiers::keep);
      unproven_ = unproven_ || !proven(ev);
      accept(std::move(ev));
    }
  }

  // The most residents any plan holds beside the largest step workspace.  With a pricing there is no such bound: a
  // pass that does not read a source weight says nothing against a subset that keeps it.
  uint64_t subset_limit() const {
    if (pricing_ || !in_.budgets.device_bytes) return UINT64_MAX;
    uint64_t workspace = 0;
    for (const auto& step : m_.steps) workspace = std::max(workspace, step.workspace_bytes());
    return in_.budgets.device_bytes - std::min(in_.budgets.device_bytes, workspace);
  }

  // Whether the candidate was judged whole: priced, or refused by a budget it was measured against.
  bool proven(const EvaluatedPlan& ev) const {
    if (ev.budget_truncated) return false;
    if (!pricing_) return ev.measure.walked && ev.measure.priced;
    if (!ev.quote || !ev.quote->valid) return false;
    return ev.feasible || std::any_of(ev.quote->passes.begin(), ev.quote->passes.end(),
                                      [](const PrefillPassPrice& pass) { return !pass.fits; });
  }

  // ---- Any domain: one placement, worked out from the plan that keeps nothing ----

  EvaluatedPlan allocate(int pull, int stage) const {
    // Pinned weights are not demoted yet: keeping weights on the device may close the pinned deficit first.
    ResidencyChoice choice = nothing_kept(pull, stage);
    EvaluatedPlan floor = evaluate(choice, FixedTiers::keep);
    if (floor.budget_truncated || !floor.measure.walked) return floor;
    Allocation kept = allocate_residency({in_, weights_, uses_, rows_, floor, resident_limit_, passes()}, &choice);
    if (kept.changed) {
      EvaluatedPlan placed = fit_device(evaluate(choice, FixedTiers::demote), std::move(kept.promoted), &choice);
      if (placed.feasible && better_than_floor(placed, floor, kept.relieved_spill)) floor = std::move(placed);
    }
    if (!floor.feasible && !in_.fixed_host_pageable.empty() && floor.measure.device_fits &&
        !floor.measure.pinned_fits) {
      EvaluatedPlan demoted = evaluate(nothing_kept(pull, stage), FixedTiers::demote);
      if (demoted.feasible) floor = std::move(demoted);
    }
    return floor;
  }

  // The allocation estimates overlap and packing; only the walk knows the arena, the FIFO and the return's cost.
  bool better_than_floor(const EvaluatedPlan& placed, const EvaluatedPlan& floor, bool relieved_spill) const {
    if (relieved_spill) {
      if (placed.measure.pageable_bytes >= floor.measure.pageable_bytes) return false;
      if (in_.decode_held_peak_bytes && placed.measure.held_vram_bytes > in_.decode_held_peak_bytes) return false;
    }
    if (!floor.feasible) return true;
    return execution_ms(placed) <= execution_ms(floor) + kMsEps && better_measure(placed.measure, floor.measure);
  }

  // Where the kept weights overflow the device once packed beside the ring, sends back as few as cover the measured
  // deficit, or more where the last round's bytes hardly moved it.  First those used farthest from the step at the
  // peak; for equal distances, the last ones chosen.
  EvaluatedPlan fit_device(EvaluatedPlan placed, std::vector<int> kept, ResidencyChoice* choice) const {
    constexpr int kMaxRounds = 6;
    uint64_t least = 0;
    for (int round = 0; round < kMaxRounds && !kept.empty(); ++round) {
      const uint64_t deficit = placed.measure.device_deficit_bytes;
      if (placed.feasible || placed.budget_truncated || !placed.measure.walked || placed.measure.device_fits ||
          deficit == 0) {
        break;
      }
      const int peak = streamed_peak_step(placed.walk);
      const auto distance = [&](int id) {
        const int steps = uses_.cyclic_distance(id, peak);
        return steps <= placed.plan.pull_ahead ? 0 : steps;
      };
      std::stable_sort(kept.begin(), kept.end(), [&](int a, int b) { return distance(a) < distance(b); });
      uint64_t freed = 0;
      while (!kept.empty() && freed < std::max(deficit, least)) {
        const size_t id = size_t(kept.back());
        kept.pop_back();
        choice->resident[id] = 0;
        freed += m_.objects[id].bytes;
      }
      placed = evaluate(*choice, FixedTiers::demote);
      const uint64_t left = placed.measure.device_deficit_bytes;
      const bool moved = left < deficit && (deficit - left) * 2 >= freed;
      least = moved ? 0 : std::max(freed * 2, left);
    }
    return placed;
  }

  // ---- The winner ----

  void fill(ResidencySolverResult* out) {
    out->ok = true;
    // Its own decisions and walk over the solved manifest, never the first pass's projection.
    out->walk_plan = std::move(best_->plan);
    out->walk_result = std::move(best_->walk);
    out->timing = best_->quote ? quoted_timing(*best_->quote) : std::move(best_->timing);
    out->held_vram_bytes = best_->measure.held_vram_bytes;
    out->pinned_peak_bytes = best_->measure.pinned_peak_bytes;
    out->private_host_ram_bytes = best_->measure.private_ram_bytes;
    out->row_result_pinned_peak_bytes = out->walk_result.host_peak_by_kind[size_t(ObjectKind::row_result)];
    out->prefill_quote = best_->quote;
    count_objects(out);
    out->hand_plan.name = in_.plan_name;
    out->hand_plan.model = in_.model_name;
    out->hand_plan.shape = in_.shape;
    out->hand_plan.pull_ahead = out->walk_plan.pull_ahead;
    out->hand_plan.stage_ahead = out->walk_result.pageable_bytes > 0 ? out->walk_plan.stage_ahead : 0;
  }

  // What was compared is the quote, so the timing states its totals (ResidencySolverResult::prefill_quote).
  static PassTiming quoted_timing(const PrefillQuote& q) {
    PassTiming t;
    t.valid = true;
    t.pass_ms = q.pass_ms;
    t.compute_total_ms = q.compute_ms;
    t.exposed_transfer_total_ms = q.exposed_transfer_ms;
    t.vmm_pass_total_ms = q.vmm_pass_ms;
    t.decode_copy_back_ms = q.decode_copy_back_ms;
    t.kv_reload_ms = q.kv_reload_ms;
    t.transition_vmm_ms = q.transition_vmm_ms;
    t.ttft_ms = t.pass_ms + t.decode_copy_back_ms + t.kv_reload_ms + t.transition_vmm_ms;  // price_walk_pass's order
    t.total_ms = q.keys.total_ms;
    t.stage_bytes_total = q.stage_bytes;
    t.hosted_read_bytes_total = q.hosted_bytes;
    t.hosted_read_total_ms = q.hosted_kv_ms;  // a pass that placed it serially (no reader step) included
    t.move_in = q.move_in;
    return t;
  }

  void count_objects(ResidencySolverResult* out) const {
    for (const auto& o : m_.objects) {
      if (o.bytes == 0) continue;
      const size_t id = size_t(o.id);
      if (o.kind == ObjectKind::row_result) {
        ++(out->walk_plan.hold_between_uses[id] ? out->held_row_result_objects : out->spilled_row_result_objects);
      } else if (!is_weight_object_kind(o.kind)) {
        continue;
      } else if (out->walk_plan.keep[id] == Keep::resident) {
        out->resident_weight_bytes += o.bytes;
        ++out->resident_weight_objects;
      } else if (out->walk_plan.keep[id] == Keep::streamed && out->walk_plan.host_pageable[id]) {
        out->streamed_pageable_weight_bytes += o.bytes;
      }
    }
  }

  const ResidencySolverInput& in_;
  const ResourceManifest& m_;
  const PrefillPricing* pricing_;
  PrefillWalkBudget& budget_;
  const WalkIndex index_;
  const UseTimeline& uses_;
  std::vector<int> weights_;  // the searched ones
  std::vector<RowHold> rows_;
  bool certify_ = false;
  CandidatePricer pricer_;
  uint64_t resident_limit_ = UINT64_MAX;

  std::optional<EvaluatedPlan> best_;
  Refusal last_refusal_{"", ResidencyFailKind::other};
  bool unproven_ = false;
};

}  // namespace

ResidencySolverResult search_shape(const ResidencySolverInput& input, const PrefillPricing* pricing,
                                   PrefillWalkBudget* budget) {
  const size_t walks_before = budget->walks_used;
  ResidencySolverResult out;
  RingDepths depths;
  std::optional<Refusal> refused = check_input(input);
  if (!refused) refused = legal_depths(input, pricing, &depths);
  if (!refused) {
    ShapeSearch search(input, pricing, budget);
    search.run(depths, &out);
    if (!out.ok) refused = search.failure(out, budget->walks_used - walks_before);
  }
  if (refused) {
    out.fail_kind = refused->kind;
    out.error = "solve_prefill_residency: " + refused->why;
  }
  out.walks_evaluated = budget->walks_used - walks_before;
  out.budget_exhausted = budget->exhausted;
  return out;
}

}  // namespace flyx::plan
