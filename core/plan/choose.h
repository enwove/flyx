// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Chooser (2D offload): the objective. Section 13 seam: one small interface,
// exactly one implementation today (lowest total price), dedicated unit tests
// in tests/core/plan/choose_test.cpp. A latency limit, energy, or a TTFT
// contract would replace it here, if the owner ever asks for one. Pure plain
// data in and out: no backend calls, no clocks, no allocations.
#pragma once

#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include "core/plan/offload_plan.h"

namespace flyx::plan {

inline const char* choose_implementation_name() { return "lowest_total_price"; }

// One priced candidate: the plan and its total price (moves + passes, as the
// PlanTable entry records beside the plan). ok=false: unpriceable; skipped.
struct PricedCandidate {
  OffloadPlan plan;
  double total_ms = 0;
  bool ok = false;
  bool operator==(const PricedCandidate&) const = default;
};

// Lowest total price wins (first index on ties, deterministic). -1 where no
// candidate is priceable (the caller refuses). Bounded steps, zero
// allocation, no seams on the path.
inline int choose(std::span<const PricedCandidate> priced) {
  int best = -1;
  for (size_t i = 0; i < priced.size(); ++i) {
    const auto& c = priced[i];
    if (!c.ok || !(c.total_ms >= 0) || !std::isfinite(c.total_ms)) continue;
    if (best < 0 || c.total_ms < priced[size_t(best)].total_ms) best = int(i);
  }
  return best;
}

}  // namespace flyx::plan
