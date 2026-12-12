// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 JSONL plan trace formatting & gated writer (--plan-trace FILE),
// Section 8 Fifth Revision of docs/design/offload-plan.md.
// Strictly gated behind PlanTraceWriter::enabled(): when disabled (--plan-trace
// not passed), callers pay zero string formatting, zero allocation, and zero I/O.
#pragma once

#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "core/exec/shape_executor.h"
#include "core/exec/plan_runtime.h"
#include "core/exec/startup_measurement.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_prices.h"
#include "core/plan/plan_trace.h"
#include "core/plan/speed_table.h"

namespace flyx::exec {

struct SpeedSeriesTraceRecord {
  plan::BatchKind batch = plan::BatchKind::single;
  std::string scope;
  std::string axis;
  std::vector<plan::SeriesTrace::Point> points;
  std::string bound_mode;  // "exact_point" or "two_rule_bound"
  double bound_ms = 0.0;
};

struct StartupRowBufferTrace {
  int width = 0;
  uint64_t bytes = 0;
  uint64_t free_before = 0;
  uint64_t free_after = 0;
  double alloc_ms = 0.0;
  double free_ms = 0.0;
};

struct StartupTraceRecord {
  double startup_measurement_ms = 0.0;
  bool cache_hit = false;
  std::string cache_key;
  int scopes_measured = 0;
  std::vector<std::string> scopes_skipped_for_vram;
  std::vector<StartupWidthRoom> width_shortfalls;
  std::vector<int> layout_independent_widths;
  std::vector<StartupRowBufferTrace> preopen_row_buffers;
  std::string preopen_refusal;
  std::vector<StartupMidpoint> midpoints;
  std::vector<StartupClockObservation> clock_observations;
  std::vector<StartupWorkContradiction> remeasured_contradictions;
  // What the wide widths took: the per-layer residency a width was measured under, or why none leaves it room (bytes).
  std::vector<std::string> width_notes;
};

struct LoadCapabilityTraceRecord {
  bool layer_by_layer_offered = false;
  std::string layer_by_layer_not_offered_reason;
  interfaces::ColdExpertPath opened_cold_path = interfaces::ColdExpertPath::gpu_reads_ram;
  std::string opened_cold_path_source;  // "option" | "pick"
};

struct PricesTelemetryTraceRecord {
  uint64_t build_generation = 0;
  std::string reason;
  size_t merged_candidates = 0;
  size_t program_count = 0;
  size_t memory_bytes = 0;
  double build_ms = 0.0;
  double lookup_p50_ns = 0.0;
  double lookup_p99_ns = 0.0;
  double lookup_worst_ns = 0.0;
};

struct RouterTraceEntry {
  int layer = -1;
  int resident_experts = 0;
  int rows = 0;
  int observed_distinct = 0;
  double observed_touched = 0.0;
  int physical_distinct = 0;
  double physical_touched = 0.0;
};

struct CandidateTraceEntry {
  int candidate_index = -1;
  plan::OffloadPlan plan;
  bool ok = false;
  bool pruned = false;
  bool feasible_unpriced = false;
  bool measured_decode_graph = false;
  double lower_bound_ms = 0.0;
  double total_ms = 0.0;
  double move_out_ms = 0.0;
  double pass_ms = 0.0;
  double move_back_ms = 0.0;
  std::string missing;
  bool uses_assumed_values = false;
  std::vector<std::string> assumed_values;
};

struct DecodeReuseTraceRecord {
  uint64_t generation_id = 0;
  uint64_t first_lookup_unit_id = 0;
  uint64_t prices_generation = 0;
  int rows = 0;
  uint64_t reuse_count = 0;
  plan::OffloadPlan chosen_plan;
  double priced_total_ms = 0.0;
  double actual_total_ms_sum = 0.0;
  double actual_min_ms = 0.0;
  double actual_max_ms = 0.0;
};

struct DistinctRunnerUp {
  bool found = false;
  plan::OffloadPlan plan;
  double total_ms = 0.0;
  std::string reason;
};

// Selects the cheapest priceable (ok && !pruned) candidate whose actual executed passes
// for this unit differ from the winner's. When tied within tolerance, labels
// "tie decided by canonical order" (never "higher total priced ms").
DistinctRunnerUp select_distinct_runner_up(const plan::PlanPrices& prices, const plan::WorkKey& key,
                                           const plan::SplitInput& split_input, const plan::OffloadPlan& winner_plan,
                                           double winner_ms, const plan::CompressedSplit& winner_split,
                                           const std::vector<plan::PickScratch::EvaluatedCandidate>& evaluated,
                                           plan::SessionKvState session_kv = {});

struct UnitTraceRecord {
  uint64_t unit_id = 0;
  plan::BatchKind batch = plan::BatchKind::single;
  int rows = 0;
  int64_t context_length = 0;
  uint64_t session = 0;
  int draft_tokens = 0;
  std::vector<int> cuts;
  struct Request {
    int64_t context_length = 0;
    int rows = 0;
    uint64_t session = 0;
  };
  std::vector<Request> requests;
  void set_work(const plan::WorkKey& key, plan::SessionKvState session_kv);
  std::vector<plan::SplitRun> split_runs;

  bool hit = false;
  std::string no_plan_reason = "none";
  std::string optimality = "none";  // certified_minimum | cheapest_priceable | none
  std::string implementation = "compiled";  // compiled | plain
  std::string run_price_mode = "exact";     // exact | sampled
  double lookup_ns = 0.0;
  int steps_taken = 0;
  int op_count = 0;
  int pruned_count = 0;

  plan::OffloadPlan chosen_plan;
  std::vector<CandidateTraceEntry> candidates;
  plan::OffloadPlan runner_up_plan;
  double runner_up_ms = 0.0;
  std::string runner_up_reason;

  double priced_move_out_ms = 0.0;
  double priced_pass_ms = 0.0;
  double priced_move_back_ms = 0.0;
  double priced_total_ms = 0.0;
  double priced_noise_ms = 0.0;
  std::vector<double> priced_pass_ms_list;
  double priced_layer_body_ms = 0;
  double priced_decode_graph_ms = 0;
  bool priced_whole_graph = false;
  std::vector<std::pair<std::string, double>> priced_boundary_stages;
  // A prefill pass's priced stage times by kernel (the stage sum before the schedule overlaps anything), for the
  // first pass of the first run and its last pass: where a pass's priced milliseconds are spent.
  struct PricedStageSum {
    std::string stage_id;
    std::string kernel;
    int device = 0;  // interfaces::WorkStage::Device
    int calls = 0;
    double ms = 0;
    double bytes = 0;
    double flops = 0;
    double exposed_transfer_ms = 0;
  };
  struct PricedPassBreakdown {
    int context_pos = 0;
    int rows = 0;
    bool decode = false;
    double pass_ms = 0;
    double timeline_ms = 0;
    std::vector<PricedStageSum> stages;
  };
  std::vector<PricedPassBreakdown> priced_pass_breakdowns;

  int exposed_transfers = 0;
  int hidden_transfers = 0;
  std::vector<plan::JoinStats> joins;

  double actual_move_out_ms = 0.0;
  double actual_pass_ms = 0.0;
  double actual_move_back_ms = 0.0;
  double actual_total_ms = 0.0;
  double plan_ms = 0.0;
  std::vector<LayerShape> decode_residency;
  std::optional<uint64_t> decode_pinned_process_bytes;
  ShapeMoveReport move_out_by_kind;
  ShapeMoveReport move_back_by_kind;
  uint64_t actual_weight_bytes_out = 0;
  uint64_t actual_weight_bytes_back = 0;
  std::vector<ExecutorResidencyCall> residency_calls;
  std::vector<ExecutorPassOutcome> pass_outcomes;
  std::vector<RouterTraceEntry> router_observations;

  // Section 3 dual solve, gap record, and transfer/compute balance fields.
  std::optional<plan::OffloadPlan> optimal_plan;
  double optimal_total_ms = 0.0;
  bool gap_known = false;
  // The Optimal solve's winner, and whether it is an Executable layout appended to the Optimal set (a gap in the
  // Optimal generator that Optimal <= Executable would otherwise hide).
  bool optimal_picked = false;
  bool optimal_from_executable = false;
  bool has_gap = false;
  double gap_ms = 0.0;
  std::vector<std::string> missing_actions;
  int w_star = 0;
  int picked_width_balance = 0;  // 0=none, 1=at_w_star, 2=past_w_star, -1=below_w_star
  double balance_compute_saved_ms = 0.0;
  double balance_extra_return_ms = 0.0;
  std::vector<plan::GeneratedLayoutTrace> generated_layouts;

  bool needs_rebuild = false;
  std::string refusal_reason;
};

// Populates uses_assumed_values / assumed_values on every CandidateTraceEntry in rec
// by inspecting PlanPrices::merged_candidates / raw_layer_inputs.
void populate_assumed_values(const plan::PlanPrices& prices, UnitTraceRecord& rec);

std::string format_startup_trace(const StartupTraceRecord& rec);
std::string format_load_capability_trace(const LoadCapabilityTraceRecord& rec);
std::string format_speed_series_trace(const SpeedSeriesTraceRecord& rec);
std::string format_prices_telemetry_trace(const PricesTelemetryTraceRecord& rec);
std::string format_unit_trace(const UnitTraceRecord& rec, const plan::PlanPrices* prices = nullptr);
std::string format_decode_reuse_trace(const DecodeReuseTraceRecord& rec);

class PlanTraceWriter {
 public:
  PlanTraceWriter() = default;
  ~PlanTraceWriter();

  PlanTraceWriter(const PlanTraceWriter&) = delete;
  PlanTraceWriter& operator=(const PlanTraceWriter&) = delete;

  bool open(const std::string& path, std::string* err = nullptr, bool append = false);
  void close();

  bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
  const std::string& path() const { return path_; }
  uint64_t lines_written() const noexcept { return lines_written_.load(std::memory_order_relaxed); }

  void write_startup(const StartupTraceRecord& rec);
  void write_load_capability(const LoadCapabilityTraceRecord& rec);
  void write_speed_series(const SpeedSeriesTraceRecord& rec);
  void write_prices_built(const plan::PlanPrices& prices, double build_ms);
  void write_prices_telemetry(const PricesTelemetryTraceRecord& rec);
  void write_lookup(const plan::PlanPrices& prices, const plan::WorkKey& key, const plan::SplitInput& split_input,
                    const plan::PickedPlan& picked, const plan::PickScratch& scratch, double lookup_us,
                    plan::SessionKvState session_kv = {});
  void write_unit(const UnitTraceRecord& rec, const plan::PlanPrices* prices = nullptr);
  void write_decode_reuse(const DecodeReuseTraceRecord& rec);
  void write_refusal(const std::string& what, const std::string& missing, const std::string& invalidated);
  void write_raw_line(const std::string& json_line);

 private:
  void write_line(const std::string& json_line);

  std::atomic<bool> enabled_{false};
  std::atomic<uint64_t> lines_written_{0};
  mutable std::mutex mu_;
  std::string path_;
  std::ofstream out_;
  std::vector<std::pair<plan::OffloadPlan, std::vector<std::string>>> cached_assumed_values_;
};

}  // namespace flyx::exec
