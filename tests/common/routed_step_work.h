// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The step work a planner test states where its model has no description to price: the manifest's own estimate, each
// row of a layer routing to `top_k` of its experts.
#pragma once

#include <cstddef>

#include "core/plan/unified_planner.h"

namespace flyx::test {

inline plan::EstimateWorkForStepFn routed_step_work(int top_k) {
  return [top_k](const interfaces::ResourceManifest& m, int step, int, int64_t ctx) {
    plan::StepWorkEstimate w = plan::estimate_manifest_step_work(m, step, ctx);
    if (m.steps[size_t(step)].physical_layer >= 0) w.moe_top_k = top_k;
    return w;
  };
}

}  // namespace flyx::test
