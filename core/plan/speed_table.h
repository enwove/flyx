// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 SpeedTable (2D offload): the uniformly measured transfer rates, fixed
// costs, and staged kernel/stage samples collected while running. It records
// only what the hardware measured (bytes/ms, launch/sync/capture costs, one
// step's measured time); per-layer work comes from each layer kind's model
// code (core/interfaces/layer_work.h), bytes/fit/switch from L2, and pricing
// from L3 (core/plan/rank_candidates.h). Time comes ONLY from measurement:
// peak hardware rates live separately in DiagnosticPeakRates and never
// participate in ranking, gates, or authorization.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

// How a SpeedTableValue was established: measured on this machine, estimated from
// device physics, or unknown (never guessed: a candidate needing an unknown
// required input is refused as an incomplete estimate, never ranked).
enum class TimeCountedBy { measurement = 0, physics_estimate = 1, unknown = 2 };

struct SpeedTableValue {
  double value = 0;
  TimeCountedBy counted_by = TimeCountedBy::unknown;
  int sample_count = 0;
  std::string scope;
  bool interpolated = false;
};

// Host memory class for PCIe and host staging transfers: pinned vs pageable.
enum class HostMemoryClass { pinned = 0, pageable = 1 };

// Which phase a staged sample prices: prefill passes or decode rounds. A
// sample never crosses phases: a prefill sample never prices a decode round.
enum class WorkPhase { prefill = 0, decode = 1 };

// One staged sample for measured_stage_ms: the measured time of the step(s)
// it declares, matched only where phase, device, precision, kernel,
// placement, exact observed context/rows point, timing boundary, execution
// shape (rows, threads, dtype, kernel), covered devices/kernels, and layer
// all agree. An empty kernel never matches anything. Beyond an exact observed
// point, ONLY a typed StageTimeBound derived from a MeasurementSeries can
// authorize.
struct MeasuredStageSample {
  WorkPhase phase = WorkPhase::prefill;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string placement_id;  // the placement id this measurement applies to
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  std::string kernel;  // block kernel identity (non-empty; empty matches nothing)
  int min_context_pos = 0;
  int max_context_pos = 0;  // the context range: a short-context sample never matches a long stage
  int min_rows = 0;
  int max_rows = 0;
  // Work on the step's binding resource axis (FLOPs where the stage has FLOPs,
  // else bytes) when indexed as a per-kernel work-axis point in SpeedTable.
  // Non-positive keeps legacy exact-scope/row matching only.
  double work = 0;
  std::string timing_boundary;  // must match the stage's boundary
  int layer_index = -1;
  // 1 entry for a single-stage sample; several for a whole-layer sample whose
  // declared stages are replaced ONCE collectively (never double-counted).
  std::vector<std::string> covered_stages;
  // Covered devices/kernels parallel to covered_stages: every covered stage's
  // device and kernel must match the corresponding entry (empty matches
  // nothing). Binds the elapsed time to its covered devices and kernels.
  std::vector<interfaces::WorkStage::Device> covered_devices;
  std::vector<std::string> covered_kernels;
  // Execution shape the sample was measured at: rows (via min/max_rows),
  // threads, dtype (via precision), kernel (above). A sample never reuses
  // across mismatched threads/dtype/kernel/device.
  int cpu_threads = 1;
  double ms = 0;
  int sample_count = 0;
  // Measured spread of repeated samples for this entry: the comparison bound
  // for formula-vs-measurement diagnosis. With < 2 samples there is no bound.
  double spread_ms = 0;
  std::string scope;
  // Exact observed point coordinates when a sample declares a wider span: a
  // flat MeasuredStageSample always matches ONLY its single exact observed
  // point (observed_* when set, else when min == max on both context & rows).
  std::optional<int> observed_rows;
  std::optional<int> observed_context_pos;
  std::optional<int> observed_context_end;
};

// Typed 1D measurement series fixing EVERY timing input while letting
// exactly one size variable vary (`varies = rows`, `context_length`, or
// `bytes`). For compute stages (`rows` / `context_length`), scope fixes phase,
// precision, placement_id, device, kernel variant, timing_boundary,
// layer_index, cpu_threads, and fixed_rows / fixed_context_pos. For transfer
// stages (`bytes`), scope fixes transfer direction (`device`: pcie_h2d,
// pcie_d2h, disk, host_ram_stage), `host_memory_class` (pinned vs pageable),
// and optional `link_id`. All entries sharing identical scope keys merge into
// ONE logical series and are validated together: if ANY pair violates rule (a)
// or rule (b), the whole logical series yields NO inferred bounds (exact
// observed points remain valid for exact execution, and MeasuredTimeDiff is
// still emitted).
struct MeasurementSeries {
  enum class Varies { rows = 0, context_length = 1, bytes = 2 };

  struct Point {
    int rows = 0;            // exact row count observed
    int context_pos = 0;     // exact context start observed
    int context_length = 0;  // exact history length observed (when varies == context_length)
    double work = 0;         // binding work coordinate (FLOPs where > 0, else bytes)
    double ms = 0;
    int sample_count = 0;
    double spread_ms = 0;
    double bytes = 0;        // exact byte count observed (when varies == bytes)
  };

  Varies varies = Varies::rows;
  WorkPhase phase = WorkPhase::prefill;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string placement_id;
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  std::string kernel;           // non-empty exact kernel variant (compute series)
  std::string timing_boundary;  // non-empty stage_id (compute series)
  int layer_index = -1;
  int cpu_threads = 1;
  int fixed_rows = 0;         // required exact row count when varies == context_length
  int fixed_context_pos = 0;  // required exact context_pos when varies == rows
  HostMemoryClass host_memory_class = HostMemoryClass::pinned;  // transfer series memory class
  std::string link_id;        // optional transfer device/link identity
  std::vector<Point> points;
};

// PCIe rates by direction, host pinning, and copy size. Each lane holds
// measured points; between two points the rate interpolates monotonically and
// the answer is labeled interpolated = true.
struct PcieRates {
  struct Point {
    double bytes = 0;
    SpeedTableValue rate;
  };
  std::vector<Point> h2d_pinned;
  std::vector<Point> h2d_pageable;
  std::vector<Point> d2h_pinned;
  std::vector<Point> d2h_pageable;
  // Rate for a copy of `bytes` bytes. *interpolated reports interpolation.
  // Unknown (no points, or non-positive bytes with no zero point): unknown.
  SpeedTableValue at(bool h2d, bool pinned, double bytes, bool* interpolated = nullptr) const;
};

// Rejects physically impossible transfer samples: positive bytes measured at
// zero or negative time contradict physics (Fix 8). Returns true where the
// point may enter the series; false with a diagnostic where it must not.
bool is_valid_transfer_point(double bytes, double ms, std::string* diagnostic);

struct SpeedTable {
  uint64_t version = 0;
  // Staged samples collected while running: scoped measured stage times only.
  // Compute and VRAM-bound kernel stages take time ONLY from these samples
  // (exact match, whole-layer/whole-pass match, or typed MeasurementSeries
  // two-rule work-axis bound).
  std::vector<MeasuredStageSample> measured_stage_ms;
  std::vector<MeasurementSeries> measurement_series;
  // Measured transfer rates and fixed costs (TimeCountedBy::measurement
  // required for pricing transfer stages and switch edges).
  PcieRates pcie;
  SpeedTableValue disk_read_bytes_per_ms;
  SpeedTableValue shared_ram_bytes_per_ms;
  SpeedTableValue copy_start_ms;
  SpeedTableValue sync_ms;
  SpeedTableValue graph_capture_ms;
};

// Rule (a)/(b) contradiction pair recorded while validating one logical series.
struct SeriesContradiction {
  MeasurementSeries::Point lo;
  MeasurementSeries::Point hi;
  double ratio = 0;
};

// One canonical logical measurement series per unique scope key (merging all
// MeasurementSeries entries sharing that scope key, plus matching PcieRates
// measurement points for PCIe transfer scopes) and validated together under
// physical rules (a) and (b).
struct LogicalMeasurementSeries {
  MeasurementSeries::Varies varies = MeasurementSeries::Varies::rows;
  WorkPhase phase = WorkPhase::prefill;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string placement_id;
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  std::string kernel;
  std::string timing_boundary;
  int layer_index = -1;
  int cpu_threads = 1;
  int fixed_rows = 0;
  int fixed_context_pos = 0;
  HostMemoryClass host_memory_class = HostMemoryClass::pinned;
  std::string link_id;
  std::vector<MeasurementSeries::Point> raw;
  std::vector<MeasurementSeries::Point> points;  // sorted by work ascending, deduplicated
  bool broken = false;
  std::vector<SeriesContradiction> contradictions;
};

// Merges all SpeedTable measurement_series (and PcieRates measurement points)
// into exactly ONE logical series per unique scope key and validates rules (a)
// and (b) across all points in each scope.
std::vector<LogicalMeasurementSeries> build_measurement_series_index(const SpeedTable& speed);

struct TwoRuleSeriesBound {
  bool ok = false;
  double bound_ms = 0;
  double linear_interp_ms = 0;
  int sample_count = 0;
  double spread_ms = 0;
  std::string basis;
};

// Evaluates the conservative two-rule upper bound on a validated, non-broken
// LogicalMeasurementSeries for work coordinate `w` (FLOPs or bytes). Returns
// ok = false if `ls.broken` or `ls.points.empty()` or `w <= 0`.
TwoRuleSeriesBound evaluate_two_rule_series_bound(const LogicalMeasurementSeries& ls, double w);

// Logical bytes of one element of a dtype (weights and activations).
double dtype_bytes(int32_t dtype);

}  // namespace flyx::plan
