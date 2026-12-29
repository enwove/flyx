// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The residency search of one pass shape: its legal ring depths, the candidates tried at each, and the winner.
#pragma once

#include "core/plan/prefill_pricing.h"
#include "core/plan/residency_solver.h"

namespace flyx::plan {

// Solves input.shape over *input.manifest; input's callbacks are not read.  `pricing`: the shape's own, null only
// beside a manifest the search refuses (none, or a refused one).  Charges every walk to `budget`, the solve's one
// counter.
ResidencySolverResult search_shape(const ResidencySolverInput& input, const PrefillPricing* pricing,
                                   PrefillWalkBudget* budget);

}  // namespace flyx::plan
