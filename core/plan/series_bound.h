// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 two-rule series bounds (2D offload): conservative upper bounds from
// typed MeasurementSeries points (rules (a) and (b)), transfer physics
// floor diagnostics, and the small scope/rate helpers the scheduler and
// pricing share. Pure C++ with zero threads/exec deps.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "core/plan/rank_candidates.h"

namespace flyx::plan {

struct WorkBoundResult {
  bool has_series = false;
  bool found = false;
  bool is_bound = false;
  double ms = 0;  // conservative price: max_ms of the exact point or bound
  double work = 0;
  double linear_interp_ms = 0;
  std::string bound_from_samples;
  int sample_count = 0;  // < 2: prices but never authorizes (unknown noise)
  double min_ms = 0;
  double max_ms = 0;
};

struct TransferLookupResult {
  bool has_series = false;
  bool found = false;
  bool is_bound = false;
  double ms = 0;
  double linear_interp_ms = 0;
  std::string bound_from_samples;
  int sample_count = 0;      // < 2: prices but never authorizes (unknown noise)
  bool physical_violation = false;  // priced/bound time below physical_min_transfer_ms
};

bool is_measured_transfer_rate(const SpeedTableValue& v);
bool is_measured_fixed_cost(const SpeedTableValue& v);
const char* device_name(interfaces::WorkStage::Device d);
const char* phase_name(WorkPhase p);
std::string dtype_name(flyx_dtype dt);
std::string fmt_scope_num(double v);
double stage_work(const interfaces::WorkStage& stage);
void emit_work_contradiction(std::vector<MeasuredTimeDiff>* out, const std::string& scope,
                             const std::string& cid, std::optional<int> pass_pos,
                             const std::string& stage_id, const MeasurementSeries::Point& lo,
                             const MeasurementSeries::Point& hi, double ratio);
void emit_physical_min_diff(std::vector<MeasuredTimeDiff>* out, const std::string& scope,
                            const std::string& cid, std::optional<int> pass_pos,
                            const std::string& stage_id, double floor_ms, double measured_ms,
                            int sample_count);
TransferLookupResult resolve_transfer_work_bound(
    const std::vector<LogicalMeasurementSeries>& series_index, interfaces::WorkStage::Device dev,
    HostMemoryClass mem_class, double bytes, std::vector<MeasuredTimeDiff>* diffs_out,
    const std::string& scope, const std::string& cid, std::optional<int> pass_pos,
    const std::string& stage_id, const DiagnosticPeakRates* peaks = nullptr,
    bool* physical_violation_out = nullptr);
WorkBoundResult resolve_stage_work_bound(
    const std::vector<LogicalMeasurementSeries>& series_index, const interfaces::WorkStage& stage,
    double w, WorkPhase phase, const std::string& pkey, int layer_index, int cpu_threads, int query_rows,
    int query_ctx_lo, int query_ctx_hi, std::vector<MeasuredTimeDiff>* diffs_out,
    const std::string& scope, const std::string& cid, std::optional<int> pass_pos);

}  // namespace flyx::plan
