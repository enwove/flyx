// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The waits between StepExecutor's two streams, from the fence program of the pass (fence_program.h).
//
// StepExecutor (step_executor.h) runs a pass on two CUDA streams: the compute stream (steps in order) and one copy
// stream carrying, in issue order, pull_before_first (at start_pass), then per step i its pull_for_next (issued while
// step i runs, for step i + pull_ahead) and at end_step(i) its write-backs (each batch after compute(i)).  A pull batch
// waits for nothing on the copy stream but its order; compute(i) waits for the batch issued pull_ahead steps earlier
// (pull_before_first for the first pull_ahead steps).  Its other cross-stream waits come from the fence program of the
// pass (plan_step_fences): the latest compute a pull batch overwrites the reads of, the latest write-back a compute
// overwrites the bytes of.  An order the program needs that this issue order cannot give (a pull issued at step i
// over bytes compute(k >= i) still reads, a compute that would wait for a write-back not yet issued) refuses the pass.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "backends/cuda/runtime/paged/step_lists.h"

namespace flyx::cuda::paged {

// The executor's waits for step i.
struct StepFences {
  int pull_after_compute = -1;       // the copy stream waits for compute(this) before step i's pull_for_next
  int compute_after_writeback = -1;  // compute(i) waits for the write-backs of step (this)
  bool record_compute = false;       // compute(i)'s completion is recorded (a later pull or write-back waits for it)
};

struct StepFencePlan {
  bool ok = false;
  std::string error;
  std::vector<StepFences> fences;  // per step
  size_t ops = 0, waits = 0;       // the program's
  int clamped = 0;                 // pulls for a step past the last one
};

StepFencePlan plan_step_fences(const StepLists& lists);

}  // namespace flyx::cuda::paged
