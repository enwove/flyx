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

// Which phase a staged sample prices: prefill passes or decode rounds. A
// sample never crosses phases: a prefill sample never prices a decode round.
enum class WorkPhase { prefill = 0, decode = 1 };

// One staged sample for measured_stage_ms: the measured time of the step(s)
// it declares, matched only where phase, device, precision, kernel,
// placement, context range, rows range, timing boundary, execution shape
// (rows, threads, dtype, kernel), covered devices/kernels, and layer all
// agree. An empty kernel never matches anything.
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
  // Proven conservative bound: an explicit proof that the stage (or block)
  // completes within ms over [min_context_pos, max_context_pos] x
  // [min_rows, max_rows], paired with a non-empty bound_from_samples stating the
  // basis for the bound. Unbounded samples (or records missing
  // is_proven_conservative_bound / bound_from_samples) never authorize a range:
  // they match ONLY their single exact observed point (observed_* when set on
  // a declared range, else when min == max on both context and rows).
  bool is_proven_conservative_bound = false;
  std::string bound_from_samples;
  std::optional<int> observed_rows;
  std::optional<int> observed_context_pos;
  std::optional<int> observed_context_end;
};

// Typed 1D measurement series fixing EVERY timing input (phase, precision,
// placement_id, device, kernel variant, timing_boundary, layer_index,
// cpu_threads, and one of rows or context_pos) while letting exactly one size
// variable vary (`varies = rows` or `context_length`). The two-rule bound
// applies ONLY between points within the same compatible MeasurementSeries;
// if ANY pair inside the series breaks rule (a) or rule (b), the whole series
// yields NO inferred bounds (exact observed points remain valid for exact
// execution, and MeasuredTimeDiff is still emitted).
struct MeasurementSeries {
  enum class Varies { rows = 0, context_length = 1 };

  struct Point {
    int rows = 0;            // exact row count observed
    int context_pos = 0;     // exact context start observed
    int context_length = 0;  // exact history length observed (when varies == context_length)
    double work = 0;         // binding work coordinate (FLOPs where > 0, else bytes)
    double ms = 0;
    int sample_count = 0;
    double spread_ms = 0;
  };

  Varies varies = Varies::rows;
  WorkPhase phase = WorkPhase::prefill;
  flyx_dtype precision = FLYX_DT_BF16;
  std::string placement_id;
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  std::string kernel;           // non-empty exact kernel variant
  std::string timing_boundary;  // non-empty stage_id
  int layer_index = -1;
  int cpu_threads = 1;
  int fixed_rows = 0;         // required exact row count when varies == context_length
  int fixed_context_pos = 0;  // required exact context_pos when varies == rows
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

// Logical bytes of one element of a dtype (weights and activations).
double dtype_bytes(int32_t dtype);

}  // namespace flyx::plan
