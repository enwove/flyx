// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Step 4 JSONL plan trace formatting & gated writer (--plan-trace FILE).
// Strictly gated behind PlanTraceWriter::enabled(): when disabled (--plan-trace
// not passed), callers pay zero string formatting, zero allocation, and zero I/O.
#pragma once

#include <atomic>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "core/exec/plan_runtime.h"
#include "core/plan/offload_plan.h"
#include "core/plan/plan_table.h"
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

struct StartupTraceRecord {
  double startup_measurement_ms = 0.0;
  bool cache_hit = false;
  std::string cache_key;
  int scopes_measured = 0;
  std::vector<std::string> scopes_skipped_for_vram;
};

struct TableTelemetryTraceRecord {
  uint64_t build_generation = 0;
  std::string reason;
  size_t cell_count = 0;
  int max_survivors_k = 0;
  std::vector<size_t> survivor_histogram;
  std::vector<std::pair<int, size_t>> k_histogram;
  size_t k_1_slow_pricer_cells = 0;
  std::vector<plan::TPricePoint> t_price_ladder;
  double fused_t_price_ms = 0.0;
  double t_price_ms = 0.0;
  double build_ms = 0.0;
  double lookup_p50_ns = 0.0;
  double lookup_p99_ns = 0.0;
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

struct UnitTraceRecord {
  uint64_t unit_id = 0;
  plan::BatchKind batch = plan::BatchKind::single;
  int rows = 0;
  int context_length = 0;
  int draft_tokens = 0;
  double attention_work = 0.0;
  std::vector<plan::RequestShape> requests;

  bool hit = false;
  std::string no_plan_reason = "none";  // none | no_table | wrong_batch_kind | rows_out_of_range |
                                        // context_out_of_range | launch_too_wide
  double lookup_ns = 0.0;
  int cell_rows_lo = 0;
  int cell_rows_hi = 0;
  int64_t cell_ctx_lo = 0;
  int64_t cell_ctx_hi = 0;
  plan::OffloadPlan chosen_plan;
  double runner_up_hi = 0.0;
  double runner_up_lo = 0.0;
  plan::OffloadPlan runner_up_plan;
  std::string runner_up_reason;

  double priced_move_out_ms = 0.0;
  double priced_pass_ms = 0.0;
  double priced_move_back_ms = 0.0;
  double priced_total_ms = 0.0;
  double priced_noise_ms = 0.0;
  std::vector<double> priced_pass_ms_list;

  double actual_move_out_ms = 0.0;
  double actual_pass_ms = 0.0;
  double actual_move_back_ms = 0.0;
  double actual_total_ms = 0.0;
  std::vector<ExecutorResidencyCall> residency_calls;
  std::vector<ExecutorPassOutcome> pass_outcomes;
  std::vector<RouterTraceEntry> router_observations;

  bool needs_rebuild = false;
  std::string refusal_reason;
};

std::string format_startup_trace(const StartupTraceRecord& rec);
std::string format_speed_series_trace(const SpeedSeriesTraceRecord& rec);
std::string format_table_telemetry_trace(const TableTelemetryTraceRecord& rec);
std::string format_unit_trace(const UnitTraceRecord& rec);

class PlanTraceWriter {
 public:
  PlanTraceWriter() = default;
  ~PlanTraceWriter();

  PlanTraceWriter(const PlanTraceWriter&) = delete;
  PlanTraceWriter& operator=(const PlanTraceWriter&) = delete;

  bool open(const std::string& path, std::string* err = nullptr);
  void close();

  bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
  const std::string& path() const { return path_; }
  uint64_t lines_written() const noexcept { return lines_written_.load(std::memory_order_relaxed); }

  void write_startup(const StartupTraceRecord& rec);
  void write_speed_series(const SpeedSeriesTraceRecord& rec);
  void write_table_built(const plan::PlanTable& table, double build_ms);
  void write_table_telemetry(const TableTelemetryTraceRecord& rec);
  void write_lookup(const plan::PlanTable& table, plan::BatchKind kind, int context_or_mean, int rows,
                    const plan::WorkKey& key, const plan::PlanCell& cell, double lookup_us,
                    const plan::PickScratch* scratch = nullptr);
  void write_unit(const UnitTraceRecord& rec);
  void write_refusal(const std::string& what, const std::string& missing, const std::string& invalidated);

 private:
  void write_line(const std::string& json_line);

  std::atomic<bool> enabled_{false};
  std::atomic<uint64_t> lines_written_{0};
  mutable std::mutex mu_;
  std::string path_;
  std::ofstream out_;
};

}  // namespace flyx::exec
