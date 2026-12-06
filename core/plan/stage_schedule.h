// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 stage scheduling (2D offload): dependency-ordered scheduling of stages
// into time (Scheduler, DAG, whole-layer/wall replacement, RAM sharing).
// Pure C++ with zero threads/exec deps.
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "core/plan/offload_plan.h"
#include "core/plan/series_bound.h"

namespace flyx::plan {

// Work-axis conservative bounds used when pricing stages from neighbouring
// measured points (populated only where a range/extrapolated bound applied).
struct StageTimeBound {
  std::string stage_id;
  int layer_index = -1;
  std::string kernel;
  double work = 0;
  double bound_ms = 0;
  double linear_interp_ms = 0;  // info-only linear interpolation between neighbours (0 outside span)
  std::string bound_from_samples;
  // Trace identity: the priced scope (kernel/device/precision/threads/axis)
  // and the work-axis coordinate, so the plan trace can name every priced
  // value beside the series it read.
  std::string scope;
  double axis = 0;
  bool operator==(const StageTimeBound&) const = default;
};

// One chunk's scoped work: its context span, rows, and per-layer LayerWork.
struct ChunkView {
  int ctx_lo = 0;
  int ctx_hi = 0;
  int rows = 0;
  const std::vector<interfaces::LayerWork>* layers = nullptr;  // per-layer work for THIS chunk
  int chunk = 0;
};

struct PhasePrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool all_proven = true;  // every stage priced by a matched sample or a proven bound
  std::vector<StageTimeBound> stage_time_bounds;
};

bool validate_stages(const std::vector<interfaces::WorkStage>& stages, std::string* why);

PhasePrice price_chunks(const std::vector<ChunkView>& chunks, const OffloadPlan& placement,
                         const std::optional<int>& buffer_count, const SpeedTable& speed,
                         const std::vector<LogicalMeasurementSeries>& series_index,
                         const DiagnosticPeakRates* peaks, WorkPhase phase,
                         const std::string& candidate_id, const std::string& scope, int cpu_threads,
                         std::vector<MeasuredTimeDiff>* measured_time_diffs);

}  // namespace flyx::plan
