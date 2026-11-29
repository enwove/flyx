// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The one-layer eager probe behind FLYX_KV_AUTO's measured switch (strata_profile.h): one attention layer of each
// shape whose cache keeps a low-bit copy, run eagerly (no graph, no whole round) on buffers of its own at the depths a
// schedule names, exact attention against strata attention, for each width, in paired reversed order.
#pragma once

#include <string>
#include <vector>

#include "backends/cuda/runtime/strata_profile.h"
#include "flyx/backend_abi.h"

struct flyx_bmodel;

namespace flyx::cuda {

struct StrataProbe {
  std::vector<strata_profile::Width> widths;  // [0] plain decoding (rows 1), then the primary verify width(s)
  std::vector<int> depths;                    // strata_profile::schedule's: round_at first, then the deep ones
  int round_at = 0;
  double target_ms = strata_profile::kTargetMs, budget_ms = strata_profile::kBudgetMs;
};

// Measures `probe`'s depths for `layout` (FLYX_KV_AUTO, a copy kept) on `m`: fills `out` (the placement, the visits,
// their bytes a position, the host-to-device rates, a Point for each depth measured and each width, complete, wall_ms).
// Starts no depth the deadline (budget_ms from its start) would not leave room for; frees what it allocated and
// leaves every device buffer it borrowed as it found it.  false and `why` where nothing could be measured (no attention
// reads a copy, no memory for the short depth, a CUDA error): the advice then stays the fallback's.
bool probe_strata(flyx_bmodel* m, const flyx_seq_layout& layout, const StrataProbe& probe,
                  strata_profile::Evidence* out, std::string* why);

}  // namespace flyx::cuda
