// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 two-rule series bounds (2D offload): conservative upper bounds from
// typed MeasurementSeries points (rules (a) and (b)), transfer physics
// floor diagnostics, diagnosis records, and the small scope/rate helpers the
// scheduler and pricing share. Pure C++ with zero threads/exec deps.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/speed_table.h"

namespace flyx::plan {

// MeasuredTimeDiff: diagnosis record when a measured elapsed time differs from
// its baseline beyond the measured spread:
// - compared_with == formula: measured stage/layer/pass vs formula at same work.
// - compared_with == narrower_pass: larger-work / wider point in one exact scope
//   violates rule (b) (higher ms/work than smaller work) or rule (a) (lower
//   total ms than smaller work).
// - compared_with == combined_steps: whole-pass measurement vs step-schedule
//   build beyond measured spread.
// Diagnosis only — never changes candidate order, excludes, or narrows.
// With < 2 samples there is no verdict: has_enough_samples is false and only the
// ratio is reported.
struct MeasuredTimeDiff {
  enum class ComparedWith { formula = 0, narrower_pass = 1, combined_steps = 2 };

  ComparedWith compared_with = ComparedWith::formula;
  std::string scope;
  std::string candidate_id;
  std::optional<int> pass_pos;
  std::string stage_id;  // the mismatching stage (or "layer:N" / "pass")
  double formula_ms = 0;  // formula estimate (formula) or scheduled step-sum (combined_steps)
  double measured_ms = 0;
  double ratio = 0;  // measured_ms / baseline (or wider_ms_per_row / narrower_ms_per_row)
  double spread_ms = 0;
  int sample_count = 0;
  bool has_enough_samples = false;  // true only where >= 2 samples so spread can judge
  int narrower_rows = 0;
  int wider_rows = 0;
  double narrower_ms_per_row = 0;
  double wider_ms_per_row = 0;
  double narrower_work = 0;
  double wider_work = 0;
  bool operator==(const MeasuredTimeDiff&) const = default;
};

// Strictly diagnostic-only peak hardware limits (used ONLY for
// MeasuredTimeDiff with compared_with = formula to show how far a measured
// kernel is from the hardware roofline, and for the transfer physics floor
// below). NEVER a time source or veto for ranking, gates, execution
// authorization, or lookup tables.
struct DiagnosticPeakRates {
  double vram_bytes_per_ms = 0;
  double ram_bytes_per_ms = 0;
  double gpu_flops_per_ms = 0;
  int gpu_flops_dtype = FLYX_DT_BF16;
  double cpu_flops_per_ms = 0;  // per thread
  int cpu_flops_dtype = FLYX_DT_BF16;
  double pcie_bytes_per_ms = 0;  // peak PCIe bus rate (0: unknown, no floor)
  bool operator==(const DiagnosticPeakRates&) const = default;
};

// The ONLY valid lower bound on a transfer is physics: bytes / peak_bus_rate
// from DiagnosticPeakRates. A measured point is NOT a lower bound and
// an extrapolated upper bound is NOT a lower bound either. Returns 0 where the
// peak rate is unknown (no floor can be judged). Peak rates are allowed here
// strictly as an evidence sanity check, NEVER for pricing.
double physical_min_transfer_ms(double bytes, const DiagnosticPeakRates& peaks);

// A refused candidate and why: unknown quotes, over budget, or an incomplete
// estimate. Unknown-quote refusals are what shadow watches for.
struct RejectedCandidate {
  std::string candidate_id;
  std::string reason;
  bool operator==(const RejectedCandidate&) const = default;
};

struct WorkBoundResult {
  bool has_series = false;
  bool found = false;
  bool is_bound = false;
  double ms = 0;        // conservative price: max_ms of the exact point or bound
  double noise_ms = 0;  // min-max spread of the measured point(s) this bound is read from
  double work = 0;
  double linear_interp_ms = 0;
  std::string bound_from_samples;
  int sample_count = 0;  // < 2: prices but never authorizes (unknown noise)
  double min_ms = 0;
  double max_ms = 0;
  double seg_w_lo = 0;
  double seg_w_hi = 0;
  int seg_tag = 0;
};

struct TransferLookupResult {
  bool has_series = false;
  bool contradicted = false;
  bool found = false;
  bool is_bound = false;
  double ms = 0;
  double noise_ms = 0;
  double linear_interp_ms = 0;
  std::string bound_from_samples;
  int sample_count = 0;      // < 2: prices but never authorizes (unknown noise)
  bool physical_violation = false;  // priced/bound time below physical_min_transfer_ms
  double seg_w_lo = 0;
  double seg_w_hi = 0;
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
    bool* physical_violation_out = nullptr, bool build_basis = true);
WorkBoundResult resolve_stage_work_bound(
    const std::vector<LogicalMeasurementSeries>& series_index, const interfaces::WorkStage& stage,
    double w, WorkPhase phase, const std::string& pkey, int layer_index, int cpu_threads, int query_rows,
    int query_ctx_lo, int query_ctx_hi, std::vector<MeasuredTimeDiff>* diffs_out,
    const std::string& scope, const std::string& cid, std::optional<int> pass_pos,
    bool build_basis = true);

}  // namespace flyx::plan
