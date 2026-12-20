// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "core/plan/planner/planner.h"

namespace flyx::test {
// Build an independent one-row workload at the requested live KV position.
inline plan::PlanRequest row_at(plan::PlanRequest r, int64_t end, bool cache = true) {
  r.work.rows = 1;
  r.work.pos_begin = std::max<int64_t>(0, end - 1);
  r.work.passes.reset();
  r.candidate_shapes.clear();
  r.hand_plan_override = nullptr;
  r.use_cache = cache;
  return r;
}
}  // namespace flyx::test
