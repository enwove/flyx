// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A plan's steps as the lists the step executor runs, every piece checked against its object and the arena.
#pragma once

#include "backends/cuda/runtime/paged/plan_objects.h"
#include "backends/cuda/runtime/paged/step_executor.h"

#include <cstddef>
#include <cstdint>

namespace flyx::cuda::paged {

struct PlanInput;

// The streaming arena's part of the pool: [begin, end), the carried prefill buffers its first bytes.
struct ArenaRange {
  size_t begin = 0;
  size_t carried_end = 0;
  size_t end = 0;
};

// The plan's, refused where the carried buffers do not fit in it or it does not fit in the address space.
ArenaRange plan_arena_range(const PlanInput& plan);

struct PlanSteps {
  StepLists lists;  // pull_before_first, stage_before_first and steps; the rest is the caller's
  bool uses_arena = false;             // a piece or a workspace lies in it
  bool maps_own_addresses = false;     // a step maps or releases ranges of an object's own addresses
  bool workspace_in_arena = false;
  bool workspace_outside_arena = false;
  size_t outside_workspace_bytes = 0;  // the largest outside the arena, whole granules
  int outside_workspace_step = 0;
};

// `with_workspace`: the runtime places the steps' workspaces.
PlanSteps read_plan_steps(const PlanInput& plan, const PlanObjects& objects, const ArenaRange& arena, size_t granule,
                          bool with_workspace);

}  // namespace flyx::cuda::paged
