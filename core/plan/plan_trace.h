// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan trace (2D offload), Section 8 Fifth Revision of
// docs/design/offload-plan.md. Off by default; `--plan-trace <file>` (JSON
// lines) turns it on. The lookup path does not change: the executor writes the
// record after the lookup, and with the option off nothing is built. Pure
// string builders (no backend calls, no clocks): every timestamp comes from the
// caller so core/plan never reads a clock. summarize_bus_price is the one
// trace-only analysis helper here (still no backend calls, no clocks): the
// executor calls it only when the trace is enabled, so the lookup path pays
// nothing with the option off.
#pragma once

#include <cstdint>
#include <span>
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

// Scenario B per-class bus accounting (Section 3, one shared H2D queue):
// every H2D class of a pass summed separately, plus new-KV D2H. Directions
// are implicit in the field (only new_kv_d2h goes down).
struct BusBytesByClass {
  double weights_h2d = 0.0;       // streamed dense weights + cold experts up
  double kv_host_h2d = 0.0;       // exact KV past the device boundary up
  double copy_stage_h2d = 0.0;    // hosted low-bit copy staging up
  double refine_fetch_h2d = 0.0;  // exact refinement pairs up
  double pageable_ring_h2d = 0.0;  // pageable KV ring up
  double new_kv_d2h = 0.0;        // new KV written to host down
  bool operator==(const BusBytesByClass&) const = default;
};

// Exact one-schedule bus summary for a unit's passes (trace only): rebuilds
// the plan's per-pass LayerWork once, sums stage bytes by class/direction,
// and schedules once with event tracing for queue-vs-compute finish,
// the free budget (BW x compute span) and per-layer waits.
struct BusPriceSummary {
  bool ok = false;
  std::string missing;
  BusBytesByClass bytes;
  double total_h2d_bytes = 0.0;
  double total_d2h_bytes = 0.0;
  double h2d_finish_ms = 0.0;    // shared H2D queue finish
  double gpu_finish_ms = 0.0;    // compute finish
  double free_budget_bytes = 0.0;  // BW x GPU compute span: bytes streaming free
  std::vector<double> layer_waits_ms;  // per layer: first GPU compute start minus own upload end (>= 0)
  // Scenario B refinement accounting (Section 3, two-layer model): selected
  // pairs (engine numerics, shared backend function), physical bound, the
  // measured mean used and its sample unit count (representative pass).
  double refine_selected_pairs = 0.0;
  double refine_bound_pairs = 0.0;
  double refine_fetch_mean_per_row = -1.0;
  int refine_fetch_sample_units = 0;
  RefineFetchKind refine_fetch_kind = RefineFetchKind::unknown;
  // Scenario B copy-ring slot wait (Section 3): time chunk uploads waited for
  // a ring slot while compute could still hide more upload.
  double copy_slot_wait_ms = 0.0;
  RamContentionMode ram_mode = RamContentionMode::conservative_serialized;
  bool bidirectional_h2d_d2h = false;
  bool assumes_free_bidirectional_overlap = false;
  bool operator==(const BusPriceSummary&) const = default;
};

BusPriceSummary summarize_bus_price(const PassPricer& pricer, const OffloadPlan& plan,
                                    std::span<const PassShape> passes,
                                    const PlanTrafficOverlay* overlay = nullptr);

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
std::string format_load_admission_trace(const MemoryNeeded::CandidateQuote& winner,
                                        const std::string& kv_source = "unset_exact_everywhere");

// Post-open/post-lower observed placement verification record.
std::string format_opened_placement_trace(int prefill_align, int prefill_order, int cold_path, int gpu_layers,
                                          int gpu_experts_per_layer, uint64_t model_device_weights,
                                          uint64_t model_device_workspace, const std::string& applied_quote_id,
                                          uint64_t applied_epoch, int kv_full_precision_rows = INT32_MAX,
                                          const std::string& kv_source = "unset_exact_everywhere");

// P7 placement status record (plan_move, plan_refusal, plan_defer, plan_settle, plan_isolated).
std::string format_plan_status_trace(const char* event_type, const std::string& from_cand,
                                     const std::string& to_cand, const std::string& quote_id, uint64_t epoch,
                                     const std::string& reason);

}  // namespace flyx::plan
