// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The planner: one entry point for every step of every tree.
//
//   Plan plan(const TreeIndex&, const HardwareProbe&, const RealProbe&, const Formula&, const RequestShape&)
//
// No phase enters it.  A step is its rows, its position, its session's capacity, the width it is expected to return to
// and how often a width repeats; a model load is a step whose objects start on {Disk}; a vision encoder is a step of
// its own tree with rows = patches and nothing to return to.  What looks like a decode, a speculative verify, a short
// continuation or a long prompt is only where the same formula's terms balance:
//
//   1. The active layout holds (valid, same version, position before replan_at, rows within its widest step, and the
//      four space inequalities still true on today's report): reuse it and its graphs.  O(1), nothing moves.
//   2. Otherwise one search per GPU.  Where the step is wider than the steady width it returns to
//      (0 < next_expected_rows < rows), the steady layout for that width is planned first and every candidate is priced
//      with the causal return toward it.  Candidates are (pass p, slice s, prefetch depth d, stage-ahead a); for each,
//      the resident prefix of every expert group is filled by marginal value per byte (its touch chance over the step's
//      passes and visits) within the device budget, cold groups go to the CPU where the roofline says the CPU is faster
//      than streaming them, and the tree formula prices it.  Moves and graph capture are amortized over
//      max(1, graph_reuse_hint) steps.  The search stops once the best plan is within one evaluation's cost of its own
//      lower bound.  Only the winner (and the runner-up if the winner fails) is checked by exact pool packing
//      (core/plan/pool_layout.h at the device's granule) before the plan is materialized: per-object copy sets, the
//      replan position, pools and a flat schedule.
#pragma once

#include "core/plan/planner/tree_index.h"
#include "core/plan/types.h"

namespace flyx::plan {

class Planner {
 public:
  Plan plan(const TreeIndex& idx, const HardwareProbe& hw, const RealProbe& real, const Formula& formula,
            const RequestShape& req) const;
};

inline Plan plan(const TreeIndex& idx, const HardwareProbe& hw, const RealProbe& real, const Formula& formula,
                 const RequestShape& req) {
  return Planner{}.plan(idx, hw, real, formula, req);
}

// Whether the active layout serves `req` as it is (the planner's O(1) fast path).
bool active_layout_holds(const HardwareProbe& hw, const RealProbe& real, const RequestShape& req);

// What the executor's state is once it ran `plan`: the target copy sets live, the layout's version bumped and its
// graphs captured on it.  A reused plan changes nothing.
void apply_plan(RealProbe& real, const Plan& plan);

}  // namespace flyx::plan
