// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan to layer inputs (2D offload): the one place a plan field becomes model
// input. Section 13 seam: one small interface, exactly one implementation
// today, dedicated unit tests in tests/core/plan/layer_inputs_test.cpp. A new
// OffloadPlan field touches this function, the candidate source and the
// executor mapping, nothing else. Pure plain data in and out: no backend
// calls, no clocks.
#pragma once

#include "core/interfaces/layer_work.h"
#include "core/plan/baked_state.h"
#include "core/plan/offload_plan.h"

namespace flyx::plan {

// Fills one layer's LayerPlacementInput from the plan and the baked state:
inline const char* layer_inputs_implementation_name() { return "canonical_first_n_from_plan_plus_baked"; }
// - expert residency from the plan's resident count (canonical first-N: the
//   backend keeps the hottest by its routing profile; expert bytes are uniform
//   within a layer group, so which N is canonical never changes the bill);
// - KV device boundary and host write-back from that layer's LayerResidency /
//   LayerStatic (sessions admitted at this residency share it; KV never
//   follows weights out, so no plan field changes KV and there is no CPU
//   attention segment yet);
// - streaming flags and memory classes (weight_on_disk, weight_pageable_host)
//   for non-resident layers (stream_weights where the layer's weights are not
//   all on the device). L2-quoted byte sizes (weight_upload / staging / disk)
//   stay nullopt here: the PassPricer overlays them from the candidate's quote.
//   Measured KV partitions stay nullopt (unobserved).
interfaces::LayerPlacementInput layer_inputs_for(const OffloadPlan& plan, const BakedState& baked, int layer);

}  // namespace flyx::plan
