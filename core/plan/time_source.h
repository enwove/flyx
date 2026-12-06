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
  double min_ms = 0;
  double linear_interp_ms = 0;
  bool is_bound = false;
  std::string missing;   // exact missing scope (ok=false)
  int sample_count = 0;  // >= 2 always (single samples never bound)
  std::string basis;     // measured point or two-rule bound between which points
  bool operator==(const StageBound&) const = default;
};

struct TransferBound {
  bool ok = false;
  double ms = 0;
  double linear_interp_ms = 0;
  bool is_bound = false;
  bool has_series = false;
  bool contradicted = false;
  bool physical_violation = false;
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
  // When collect_basis == false, skips basis string formatting (zero-alloc on hit).
  StageBound stage_ms(const KernelScope& scope, double axis, int query_rows, int query_context_pos,
                      bool collect_basis = true) const;

  // Stage-oriented overload routed by PassPricer / stage_schedule so every
  // compute stage lookup flows through TimeSource with O(log N) scope indexing
  // and zero heap allocations when collect_basis == false and diffs_out == nullptr.
  StageBound stage_ms(const interfaces::WorkStage& stage, double axis, int cpu_threads, int query_rows,
                      int query_ctx_lo, int query_ctx_hi, bool collect_basis = true,
                      std::vector<MeasuredTimeDiff>* diffs_out = nullptr, const std::string* scope_name = nullptr,
                      const std::string* cid = nullptr, std::optional<int> pass_pos = std::nullopt) const;

  // Raw copies inside a pass: direction (pcie_h2d/pcie_d2h) + host memory class.
  TransferBound pcie_transfer_ms(interfaces::WorkStage::Device direction, HostMemoryClass memory_class,
                                 double bytes, bool collect_basis = true,
                                 std::vector<MeasuredTimeDiff>* diffs_out = nullptr,
                                 const std::string* scope_name = nullptr, const std::string* cid = nullptr,
                                 std::optional<int> pass_pos = std::nullopt,
                                 const std::string* stage_id = nullptr,
                                 const DiagnosticPeakRates* peaks = nullptr) const;

  // General transfer lookup (pcie_h2d, pcie_d2h, disk, host_ram_stage).
  TransferBound transfer_ms(interfaces::WorkStage::Device direction, HostMemoryClass memory_class, double bytes,
                            bool collect_basis = true, std::vector<MeasuredTimeDiff>* diffs_out = nullptr,
                            const std::string* scope_name = nullptr, const std::string* cid = nullptr,
                            std::optional<int> pass_pos = std::nullopt, const std::string* stage_id = nullptr,
                            const DiagnosticPeakRates* peaks = nullptr) const;

  // The backend's set_expert_residency, measured from flyx_residency_cost:
  // what actually executes (remaps and publication included), not raw PCIe.
  TransferBound residency_change_ms(ResidencySeries::Direction direction, double bytes,
                                    bool collect_basis = true) const;

  // Measured CUDA graph capture fixed cost (TimeCountedBy::measurement checked).
  TransferBound graph_capture_ms(bool collect_basis = true) const;

  // Coverage + monotonicity proof queries for PlanTable::build (O(log N) over
  // precomputed contiguous healthy & non-decreasing series intervals): proves
  // whether EVERY integer coordinate in [ctx_lo, ctx_hi] (or [rows_lo, rows_hi])
  // is covered by a healthy (sample_count >= 2) series AND every adjacent step
  // is provably non-decreasing for all work values w > 0.
  bool has_continuous_stage_coverage(const KernelScope& scope, int ctx_lo, int ctx_hi, int rows_lo,
                                     int rows_hi) const;
  bool has_transfer_coverage(interfaces::WorkStage::Device direction, HostMemoryClass memory_class) const;
  // Sorted contiguous healthy & monotone intervals across all kernel series
  // (used by PlanTable::build to place initial grid and shifted-pass edges).
  std::vector<std::pair<int, int>> coverage_ctx_intervals() const;
  std::vector<std::pair<int, int>> coverage_row_intervals() const;

  // Scalar L1 rates for the schedule (measured only; TimeCountedBy checked).
  const SpeedTable* speed() const { return speed_; }

  // Kind-filtered logical series index (for table builders and tests).
  const std::vector<LogicalMeasurementSeries>& index() const { return index_; }

 private:
  struct ScopeBucket {
    KernelScope scope;
    // Indices into `index_` sorted ascending by fixed_context_pos (Varies::rows).
    std::vector<std::pair<int, size_t>> rows_by_ctx;
    // Indices into `index_` sorted ascending by fixed_rows (Varies::context_length).
    std::vector<std::pair<int, size_t>> ctx_by_rows;
    // Merged contiguous inclusive [lo, hi] intervals where a healthy series exists.
    std::vector<std::pair<int, int>> healthy_ctx_intervals;
    std::vector<std::pair<int, int>> healthy_row_intervals;
  };
  struct TransferSlot {
    interfaces::WorkStage::Device device = interfaces::WorkStage::Device::pcie_h2d;
    HostMemoryClass mem_class = HostMemoryClass::pinned;
    size_t index = 0;
  };
  void build_fast_index();
  const ScopeBucket* find_bucket(const KernelScope& scope) const;

  const SpeedTable* speed_ = nullptr;
  BatchKind kind_ = BatchKind::single;
  std::vector<LogicalMeasurementSeries> index_;
  std::vector<ScopeBucket> scope_buckets_;
  std::vector<TransferSlot> transfer_slots_;
  // Per-direction residency indexes, precomputed once (Fix-2 validated):
  // the two-rule evaluator runs over these, exactly as for kernel series.
  std::vector<std::pair<ResidencySeries::Direction, LogicalMeasurementSeries>> residency_index_;
};

}  // namespace flyx::plan
