// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload), section 8 of docs/design/offload-plan.md. Off by
// default; `--plan-trace <file>` (JSON lines) turns it on. The lookup path
// does not change: the executor writes the record after the lookup, and with
// the option off nothing is built. These formatters are pure string builders
// (no backend calls, no clocks): every timestamp comes from the caller, so
// core/plan never reads a clock. The lookup path (pick_offload_plan,
// find_cell) never touches this header.
#pragma once

#include <cstdint>
#include <string>

#include "core/plan/memory_table.h"
#include "core/plan/plan_table.h"
#include "core/plan/residency.h"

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

// Load-time choose_residency decision record (per-layer LayerResidency, reserved
// workspace & committed KV state, first-load declared scenario vs measured
// distribution, seam implementation name).
std::string format_choose_residency_trace(const ResidencyResult& res, const ResidencyInput& in);

// Early or post-lower load refusal record.
std::string format_load_refusal_trace(const std::string& reason);

// Load admission record for the winning L2 quote.
std::string format_load_admission_trace(const MemoryNeeded::CandidateQuote& winner);

// Post-open/post-lower observed placement verification record.
std::string format_opened_placement_trace(int prefill_align, int prefill_order, int cold_path, int gpu_layers,
                                          int gpu_experts_per_layer, uint64_t model_device_weights,
                                          uint64_t model_device_workspace, const std::string& applied_quote_id,
                                          uint64_t applied_epoch);

// P7 placement status record (plan_move, plan_refusal, plan_defer, plan_settle, plan_isolated).
std::string format_plan_status_trace(const char* event_type, const std::string& from_cand,
                                     const std::string& to_cand, const std::string& quote_id, uint64_t epoch,
                                     const std::string& reason);

}  // namespace flyx::plan
