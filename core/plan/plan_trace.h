// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload), Section 8 Fifth Revision of
// docs/design/offload-plan.md. Off by default; `--plan-trace <file>` (JSON
// lines) turns it on. The lookup path does not change: the executor writes the
// record after the lookup, and with the option off nothing is built. Pure
// string builders (no backend calls, no clocks): every timestamp comes from the
// caller so core/plan never reads a clock.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/memory_table.h"
#include "core/plan/plan_prices.h"
#include "core/plan/residency.h"

namespace flyx::plan {

// Assumed unmeasured defaults used by a candidate's layer_inputs:
// - "assumed hybrid share 0.5": cold_path == gpu_and_cpu && !cpu_cold_share.has_value()
// - "assumed projection bytes 1/3 split": cold_access_mode == staged_projection_hold &&
//     (staged_gate_bytes < 0 || staged_down_bytes < 0 || (separate_gate_up && staged_up_bytes < 0))
std::vector<std::string> candidate_assumed_values(const PlanPrices& prices, const OffloadPlan* plan,
                                                  int merged_index = -1, int candidate_index = -1);

// Prices-built record (Section 8 R5): why prices were (re)built, the baked
// state (one LayerResidency per layer, open sessions' per-layer KV layouts,
// MemoryTable and SpeedTable versions), each seam's implementation name, the
// merged candidates, per candidate and width which run form was used (certified
// affine pieces with witnesses or residue prefix), tail coverage per segment,
// series read with measured points, value bases, build time, and memory bytes.
std::string format_prices_built_trace(const PlanPrices& prices, double build_ms);

// JSON array of a move list's priced parts (one object per part: kind, action, series, count, [experts],
// bytes, [has_host_copy on drops], ms, gb_per_s, sample); ms at full round-trip precision so the parts
// parse back to the list's total. Shared by every generated_layouts writer.
std::string format_move_parts_json(const MoveCostBreakdown& breakdown);
std::string format_request_layout_json(const std::optional<OffloadPlan>& layout);

// Lookup record (Section 8 R5): input (batch kind, request context/rows, cuts),
// split runs and fragments, every candidate's total or pruning lower bound,
// plan picked and certified vs cheapest-priceable status, price parts, winner
// critical path exposed vs hidden transfers, join stats, and lookup time.
std::string format_lookup_trace(const PlanPrices& prices, const WorkKey& key, const SplitInput& split_input,
                                const PickedPlan& picked, const PickScratch& scratch, double lookup_us,
                                SessionKvState session_kv = {});

// Refusal record: what refused, exact missing scopes, and which records it
// invalidated (caller-supplied strings).
std::string format_refusal_trace(const std::string& what, const std::string& missing,
                                 const std::string& invalidated);

// Load-time decode_layout decision record (per-layer LayerResidency, reserved
// workspace & committed KV state, first-load plain-decode prior vs measured
// distribution, seam implementation name).
std::string format_decode_layout_trace(const std::vector<LayerResidency>& res, const DecodeLayoutReport& report,
                                       const PlanFacts& facts);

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
