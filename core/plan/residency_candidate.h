// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// One candidate of the residency search: from which weights are resident and which rows are held to a whole plan (host
// tiers, ownership, K/V), walked, priced and measured against the budgets.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/plan/candidate_measure.h"
#include "core/plan/pass_timing.h"
#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

// What the search chooses; the rest of a candidate follows from it by policy.
struct ResidencyChoice {
  std::vector<uint8_t> resident;  // per object: a searched weight kept on the device for the pass
  std::vector<uint8_t> hold;      // per object: a row result held between its uses
  int pull_ahead = 1;
  int stage_ahead = 0;
};

struct EvaluatedPlan {
  WalkPlan plan;
  WalkResult walk;    // plan walked over the solved manifest: what an allocator projects from
  PassTiming timing;  // walk priced alone: what is compared without a pricing; with one, only the uncovered waits
  bool feasible = false;
  // The walk budget refused a walk this candidate needed (its own, a repair's, or a pass walk of its quote): it was
  // not fully evaluated, so it is neither feasible nor proven infeasible, and the search stops instead of going on.
  // A complete candidate evaluated before the cap keeps its values.
  bool budget_truncated = false;
  CandidateMeasure measure;
  std::shared_ptr<const PrefillQuote> quote;  // with a pricing: the candidate's quote (`first` cleared)
};

// How one solved shape walks and measures its candidates (built once per shape).
struct CandidatePricer {
  WalkOptions options;                      // the pricing's walk_options() when set, else the solver's own
  PrefillWalkBudget* budget = nullptr;      // the solve's one shared walk budget
  const PrefillPricing* pricing = nullptr;  // nullptr: the one walk against input.budgets
  bool source_timing = true;                // price the one walk too (the allocation reads its exposed waits)
  uint64_t kv_limit = UINT64_MAX;  // the most K/V and recurrent state that may stay resident beside a step's weights
};

// Whether a plan whose published pinned tiers exceed the pinned budget may move pinned weights to pageable memory.
enum class FixedTiers : uint8_t { keep, demote };

// The candidate `choice` states, repaired towards the host budgets where they refuse it.  `weights`: the searched ones.
EvaluatedPlan evaluate_residency(const WalkIndex& index, const std::vector<int>& weights,
                                 const ResidencyChoice& choice, const ResidencySolverInput& input,
                                 const CandidatePricer& pricer, FixedTiers fixed_tiers);

}  // namespace flyx::plan
