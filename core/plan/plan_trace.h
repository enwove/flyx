// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload), section 8 of docs/design/offload-plan.md. Off by
// default; `--plan-trace <file>` (JSON lines) turns it on. The lookup path
// does not change: the executor writes the record after the lookup, and with
// the option off nothing is built. These formatters are pure string builders
// (no backend calls, no clocks): every timestamp comes from the caller, so
// core/plan never reads a clock. The lookup path (pick_offload_plan,
// find_cell) never touches this header.
#pragma once

#include <string>

#include "core/plan/plan_table.h"

namespace flyx::plan {

// Table-built record: why it was (re)built, the baked state (one
// LayerResidency per layer, the open sessions' per-layer KV layouts,
// MemoryTable and SpeedTable versions), each seam's implementation name, the
// breakpoints on each axis, and per cell: bounds, the winning plan, its price
// parts, and the runner-up's price at both corners (why it lost). Plus the
// series read (scope, points) and the deduped value bases. build_ms is
// supplied by the caller (measured outside core/plan).
std::string format_table_built_trace(const PlanTable& table, double build_ms);

// Lookup record: the input (batch kind, request context/rows), the WorkKey
// (R, A), the cell hit, the plan picked, its price parts, and the lookup time
// supplied by the caller (measured outside core/plan).
std::string format_lookup_trace(const PlanTable& table, BatchKind kind, int context_or_mean, int rows,
                                const WorkKey& key, const PlanCell& cell, double lookup_us,
                                const PickScratch* scratch = nullptr);

// Refusal record: what refused, the exact missing scopes, and which records
// the refusal invalidated (all caller-supplied strings).
std::string format_refusal_trace(const std::string& what, const std::string& missing,
                                 const std::string& invalidated);

}  // namespace flyx::plan
