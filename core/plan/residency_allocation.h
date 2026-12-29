// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which rows to hold and which weights to keep on the device, worked out at once from one walk that streams them all.
#pragma once

#include <cstdint>
#include <vector>

#include "core/plan/residency_candidate.h"
#include "core/plan/residency_solver.h"
#include "core/plan/row_holds.h"
#include "core/plan/use_timeline.h"

namespace flyx::plan {

struct AllocationProblem {
  const ResidencySolverInput& input;
  const std::vector<int>& weights;   // the searched ones
  const UseTimeline& uses;
  const std::vector<RowHold>& rows;  // most valuable first
  const EvaluatedPlan& floor;        // the plan that holds and keeps none of them
  uint64_t weight_limit;             // the device budget less the largest step workspace (UINT64_MAX: no budget)
  int passes;                        // of the work: what a pull costs is paid in each
};

struct Allocation {
  bool changed = false;
  bool relieved_spill = false;  // a weight is kept only because its pinned bytes then serve a spilled one
  std::vector<int> promoted;    // the weights kept, in the order they were chosen
};

// Sets the chosen rows and weights in `choice`.  The floor's own FIFO schedule gives the uncovered milliseconds at each
// deadline, its tightest pass the device bytes left: an estimate of overlap and arena packing, for the caller to walk.
Allocation allocate_residency(const AllocationProblem& problem, ResidencyChoice* choice);

}  // namespace flyx::plan
