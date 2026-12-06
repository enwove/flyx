// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Time source (2D offload, L1): thin lookups over the one canonical series
// store. Section 13 seam: one small interface, exactly one implementation
// today (the two-rule bound over measured series), dedicated unit tests in
// tests/core/plan/time_source_test.cpp. A second implementation (another bound
// or a denser measurement grid) replaces it here. Pure plain data in and out:
// no backend calls, no clocks.
//
// Kind isolation is structural: a TimeSource is built for one BatchKind from a
// kind-filtered series index, so single vs fused_decode measurements are never
// cross-applied. Residency moves are kind-free (the move op does not depend on
// the unit), so they carry no batch axis.
#pragma once

#include <string>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "core/plan/series_bound.h"
#include "core/plan/speed_table.h"
#include "core/plan/work_key.h"

namespace flyx::plan {

// Bound (or refusal) for one lookup. ok=false names the exact missing scope;
// nothing is guessed, no estimate/fallback label is authorized.
struct StageBound {
  bool ok = false;
  double ms = 0;  // conservative bound: max_ms of the exact point or bound
  std::string missing;  // exact missing scope (ok=false)
  int sample_count = 0;  // >= 2 always (single samples never bound)
  std::string basis;  // measured point or two-rule bound between which points
  bool operator==(const StageBound&) const = default;
};

struct TransferBound {
  bool ok = false;
  double ms = 0;
  std::string missing;  // exact missing scope (ok=false)
  int sample_count = 0;
  std::string basis;  // exact point or two-rule bound (residency; empty for raw copies)
  bool operator==(const TransferBound&) const = default;
};

// One batch kind's view of the canonical store: the kind-filtered logical
// series index plus this kind's block samples. Build once per table build and
// share: lookups are reads only.
std::vector<LogicalMeasurementSeries> filter_series_for_kind(const SpeedTable& speed, BatchKind kind);
std::vector<MeasuredStageSample> filter_blocks_for_kind(const SpeedTable& speed, BatchKind kind);

class TimeSource {
 public:
  static const char* implementation_name();  // recorded in PlanTable, printed in logs/trace

  // Today's implementation: two-rule bound over measured series of `kind`
  // (plus kind-free residency series). Holds only views + value copies of the
  // filtered index; the SpeedTable must outlive it for scalar rates.
  TimeSource(const SpeedTable& speed, BatchKind kind);

  BatchKind kind() const { return kind_; }
  // Kernel series via KernelScope (kernel + LayerDims + device + dtype;
  // cpu_threads only for CPU stages). Axis: rows, or context_length for stages
  // whose layer_work says depends_on_context. query_rows/query_context_pos pin
  // the series' fixed coords (exact row count observed / context start); a
  // stage or move without a measured series refuses naming the exact scope.
  StageBound stage_ms(const KernelScope& scope, double axis, int query_rows, int query_context_pos) const;

  // Raw copies inside a pass: direction (pcie_h2d/pcie_d2h) + host memory class.
  TransferBound pcie_transfer_ms(interfaces::WorkStage::Device direction, HostMemoryClass memory_class,
                                 double bytes) const;

  // The backend's set_expert_residency, measured from flyx_residency_cost:
  // what actually executes (remaps and publication included), not raw PCIe.
  TransferBound residency_change_ms(ResidencySeries::Direction direction, double bytes) const;

  // Measured CUDA graph capture fixed cost (TimeCountedBy::measurement checked).
  TransferBound graph_capture_ms() const;

  // Scalar L1 rates for the schedule (measured only; TimeCountedBy checked).
  const SpeedTable* speed() const { return speed_; }

  // Kind-filtered logical series index (for table builders and tests).
  const std::vector<LogicalMeasurementSeries>& index() const { return index_; }

 private:
  const SpeedTable* speed_ = nullptr;
  BatchKind kind_ = BatchKind::single;
  std::vector<LogicalMeasurementSeries> index_;
  // Per-direction residency indexes, precomputed once (Fix-2 validated):
  // the two-rule evaluator runs over these, exactly as for kernel series.
  std::vector<std::pair<ResidencySeries::Direction, LogicalMeasurementSeries>> residency_index_;
};

}  // namespace flyx::plan
