// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 SpeedTable (2D offload): the uniformly measured hardware rates and fixed
// costs plus the staged samples collected while running. It records only what
// the hardware decides (bytes/ms, flops/ms, launch/sync/capture costs, one
// step's measured time); per-layer work comes from each layer kind's model
// code (core/interfaces/layer_work.h), bytes/fit/switch from L2, and pricing
// from L3 (core/plan/rank_candidates.h). It replaces StartupMeasurements and
// never decides a placement.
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
  // [min_rows, max_rows], paired with a non-empty bound_basis stating the
  // basis for the bound. Unbounded samples match ONLY their exact executable
  // scope (exact rows and context span); a range without both
  // is_proven_conservative_bound == true and non-empty bound_basis never
  // authorizes.
  bool is_proven_conservative_bound = false;
  std::string bound_basis;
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

// Nominal hardware for uniform rates: device physics measured uniformly for
// every model, separate from scoped stage timings. L3 takes both as separate
// inputs (HardwareSpecs for uniform rates, SpeedTable for scoped samples)
// and computes work / speed in execution order.
struct HardwareSpecs {
  double vram_bytes_per_ms = 0;
  double ram_bytes_per_ms = 0;
  // Concurrent host-RAM bandwidth (shared by CPU compute, PCIe copies, host
  // staging). 0/unknown: L3 serializes all host-RAM users on one timeline.
  double shared_ram_bytes_per_ms = 0;
  double gpu_flops_per_ms = 0;  // at weight_dtype_precision below
  int gpu_flops_dtype = FLYX_DT_BF16;
  double cpu_flops_per_ms = 0;  // per thread, at cpu_flops_dtype
  int cpu_flops_dtype = FLYX_DT_BF16;
  int cpu_threads = 1;
  double pcie_h2d_bytes_per_ms = 0;
  double pcie_d2h_bytes_per_ms = 0;
  double disk_read_bytes_per_ms = 0;
  bool pcie_pinned = true;
  // Fixed costs: unknown unless explicitly given (never guessed).
  double copy_start_ms = -1;    // < 0: unknown
  double sync_ms = -1;          // < 0: unknown
  double graph_capture_ms = -1;  // < 0: unknown
  bool operator==(const HardwareSpecs&) const = default;
};

struct SpeedTable {
  uint64_t version = 0;
  // Staged samples collected while running (empty in PR1, filled in PR3):
  // scoped measured stage times only. Uniform hardware rates live solely in
  // HardwareSpecs (separate input); L3 computes work / speed in order.
  std::vector<MeasuredStageSample> measured_stage_ms;

  // Physics-estimate table version: uniform rates come from HardwareSpecs
  // directly, so this only stamps the version. Kept for RankInputs keying.
  static SpeedTable nominal_estimate(const HardwareSpecs& hw);
};

// Logical bytes of one element of a dtype (weights and activations).
double dtype_bytes(int32_t dtype);

}  // namespace flyx::plan
