// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What StepExecutor counts: bytes and time of its copies, and its fence programs.
#pragma once

#include "backends/cuda/runtime/paged/page_pool.h"

#include <cstddef>
#include <cstdint>

namespace flyx::cuda::paged {

struct StepExecStats {
  VmmStats vmm;       // device VMM operations (matches walk()'s VMM pricing 1-to-1)
  VmmStats host_vmm;  // pinned host pool VMM operations (ensure_host_backing)
  uint64_t h2d_bytes = 0;
  uint64_t d2d_bytes = 0;
  uint64_t d2h_bytes = 0;
  uint64_t pull_ops = 0;     // copies issued (one for a run of neighbours)
  uint64_t pull_pieces = 0;  // the pieces they carried
  uint64_t unreleased_pass_acquisitions = 0;  // ranges finish_pass had to release itself (a walk bug)
  uint64_t unreleased_pass_bytes = 0;
  uint64_t stage_ops = 0;  // copies from pageable memory into the staging ring
  uint64_t stage_bytes = 0;
  double stage_ms = 0.0;       // the time worker threads spent in them
  double stage_wait_ms = 0.0;  // the time pulls waited for them
  double h2d_ms = 0.0;
  double d2h_ms = 0.0;
  double compute_ms = 0.0;
  size_t steps_executed = 0;

  // What was copied, and the time it took, since `start`.
  StepExecStats since(const StepExecStats& start) const {
    StepExecStats pass;
    pass.h2d_bytes = h2d_bytes - start.h2d_bytes;
    pass.d2d_bytes = d2d_bytes - start.d2d_bytes;
    pass.d2h_bytes = d2h_bytes - start.d2h_bytes;
    pass.stage_bytes = stage_bytes - start.stage_bytes;
    pass.h2d_ms = h2d_ms - start.h2d_ms;
    pass.d2h_ms = d2h_ms - start.d2h_ms;
    pass.stage_ms = stage_ms - start.stage_ms;
    pass.compute_ms = compute_ms - start.compute_ms;
    pass.steps_executed = steps_executed - start.steps_executed;
    return pass;
  }
};

// Each pass's cross-stream fences come from its fence program (step_fences.h: plan_step_fences), compiled and
// verified inline by start_pass (a 32K-token Qwen4 pass of ~6,000 ops in about a millisecond).  A pass whose program
// fails to compile or verify, or needs an order the executor's issue order cannot give, is refused (std::logic_error,
// the executor left idle).
struct FencePlanStats {
  uint64_t passes = 0;  // passes planned (with at least one step)
  uint64_t ops = 0;     // program ops, every pass
  double total_ms = 0.0;
  double max_ms = 0.0;
  // The last pass planned.
  size_t last_steps = 0;
  size_t last_ops = 0;
  size_t last_waits = 0;
  int last_clamped = 0;  // pulls for a step past the last one (read by the last step)
  double last_ms = 0.0;
};

// Every StepExecutor's fence plans in this process (tests read them after a run).
struct FencePlanTotals {
  uint64_t passes = 0;
  uint64_t refused = 0;
};
FencePlanTotals fence_plan_process_totals() noexcept;

}  // namespace flyx::cuda::paged
