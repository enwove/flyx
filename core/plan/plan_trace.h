// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload), Section 8 Fifth Revision of
// docs/design/offload-plan.md. Off by default; `--plan-trace <file>` (JSON
// lines) turns it on. The lookup path does not change: the executor writes the
// record after the lookup, and with the option off nothing is built. Pure
// string builders (no backend calls, no clocks): every timestamp comes from the
// caller so core/plan never reads a clock.
#pragma once

#include <string>

#include "core/plan/plan_prices.h"

namespace flyx::plan {

// Prices-built record (Section 8 R5): why prices were (re)built, the baked
// state (one LayerResidency per layer, open sessions' per-layer KV layouts,
// MemoryTable and SpeedTable versions), each seam's implementation name, the
// merged candidates, per candidate and width which run form was used (certified
// affine pieces with witnesses or residue prefix), tail coverage per segment,
// series read with measured points, value bases, build time, and memory bytes.
std::string format_prices_built_trace(const PlanPrices& prices, double build_ms);

// Lookup record (Section 8 R5): input (batch kind, request context/rows, cuts),
// split runs and fragments, every candidate's total or pruning lower bound,
// plan picked and certified vs cheapest-priceable status, price parts, winner
// critical path exposed vs hidden transfers, join stats, and lookup time.
std::string format_lookup_trace(const PlanPrices& prices, const WorkKey& key, const SplitInput& split_input,
                                const PickedPlan& picked, const PickScratch& scratch, double lookup_us);

// Refusal record: what refused, exact missing scopes, and which records it
// invalidated (caller-supplied strings).
std::string format_refusal_trace(const std::string& what, const std::string& missing,
                                 const std::string& invalidated);

}  // namespace flyx::plan
