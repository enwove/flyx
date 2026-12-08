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

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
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
  double ms = 0;        // conservative bound: max_ms of the exact point or bound
  double noise_ms = 0;  // min-max spread of the measured point(s) this stage is read from
  double min_ms = 0;
  double linear_interp_ms = 0;
  bool is_bound = false;
  std::string missing;   // exact missing scope (ok=false)
  int sample_count = 0;  // >= 2 always (single samples never bound)
  std::string basis;     // measured point or two-rule bound between which points
  double seg_w_lo = 0;   // closed affine segment [seg_w_lo, seg_w_hi] for exact multi-pass collapse
  double seg_w_hi = 0;
  int seg_tag = 0;       // branch id (e.g. exact vs rule_a vs rule_b) for affine segment match
  bool operator==(const StageBound&) const = default;
};

struct TransferBound {
  bool ok = false;
  double ms = 0;
  double noise_ms = 0;
  double linear_interp_ms = 0;
  bool is_bound = false;
  bool has_series = false;
  bool contradicted = false;
  bool physical_violation = false;
  std::string missing;  // exact missing scope (ok=false)
  int sample_count = 0;
  std::string basis;  // exact point or two-rule bound (residency; empty for raw copies)
  double seg_w_lo = 0;
  double seg_w_hi = 0;
  // Which sample provided `ms` (trace only; pricing never reads these):
  // seg_tag 1 = exact point, 2 = rule (b) ray from the lower bracket, 3 = rule (a) cap from the bracket.
  // min_ms/max_ms/sample_count describe the providing point; rule_b_dropped says the bracketing
  // interval lost its rule (b) ray (so rule (a) alone bounds it).
  int seg_tag = 0;
  double min_ms = 0;
  double max_ms = 0;
  bool rule_b_dropped = false;
  double bracket_lo_work = 0;  // interior bound: the healthy points it lies between (0 for an exact point)
  double bracket_lo_ms = 0;
  double bracket_hi_work = 0;
  double bracket_hi_ms = 0;
  bool operator==(const TransferBound&) const = default;
};

// One-line explanation of the sample behind a transfer bound at `bytes`: the exact point (with min/max/n),
// or rule (b) / rule (a) over the bracketing points, with "[rule(b) dropped]" when the bracket lost its ray.
// Report-only text for the plan trace; a bound without a measured series says "none".
std::string transfer_sample_text(const TransferBound& bound, double bytes);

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

  // Resolves a stable bucket index into scope_buckets_ for `(stage, cpu_threads)`
  // once (e.g. at PlanPrices::build time) so subsequent stage_ms_by_bucket_index
  // lookups skip hashing and dims comparisons completely while preserving L2/L3
  // row-threshold tier selection across TimeSource copies/moves. Returns -1 if absent.
  int32_t resolve_stage_bucket_index(const interfaces::WorkStage& stage, int cpu_threads) const noexcept;

  StageBound stage_ms_by_bucket_index(
      int32_t bucket_index, const interfaces::WorkStage& stage, double axis, int cpu_threads, int query_rows,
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

  // Measured temporary own_row_buffers lifecycle (plan_lower(temporary=1) alloc and
  // plan_free release), keyed by workspace_bytes.
  TransferBound row_buffer_alloc_ms(double bytes, bool collect_basis = true, bool serving = false) const;
  TransferBound row_buffer_free_ms(double bytes, bool collect_basis = true, bool serving = false) const;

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

  // Per-scope measured breakpoints (Section 5: only the series a candidate reads).
  void append_scope_breakpoints(const KernelScope& scope, std::vector<int>& out_rows,
                                std::vector<int64_t>& out_ctxs) const;

  // Scalar L1 rates for the schedule (measured only; TimeCountedBy checked).
  const SpeedTable* speed() const { return speed_; }

  // Kind-filtered logical series index (for table builders and tests).
  const std::vector<LogicalMeasurementSeries>& index() const { return index_; }

 private:
  struct ScopeBucket {
    KernelScope scope;
    // Indices into `index_` sorted ascending by fixed_context_pos (Varies::rows).
    std::vector<std::pair<int, size_t>> rows_by_ctx;
    // Context-independent Varies::rows series measured at ctx=0 that apply to any ctx >= 0.
    std::vector<size_t> ctx_independent_rows;
    bool ctx_independent_healthy = false;
    int ctx_independent_max_rows = 0;
    // Indices into `index_` sorted ascending by fixed_rows (Varies::context_length).
    std::vector<std::pair<int, size_t>> ctx_by_rows;
    // Merged contiguous inclusive [lo, hi] intervals where a healthy series exists.
    std::vector<std::pair<int, int>> healthy_ctx_intervals;
    std::vector<std::pair<int, int>> healthy_row_intervals;
    // Contiguous [r_lo, r_hi] intervals spanned by rows_interpolable grid series.
    std::vector<std::pair<int, int>> healthy_grid_row_intervals;
    int l2_bucket_idx = -1;
    int l3_bucket_idx = -1;
    int l2_max_rows = 0;
    int l3_max_rows = 0;
  };
  struct TransferSlot {
    interfaces::WorkStage::Device device = interfaces::WorkStage::Device::pcie_h2d;
    HostMemoryClass mem_class = HostMemoryClass::pinned;
    size_t index = 0;
  };
  struct CompositeBucketKey {
    uint64_t hash = 0;
    size_t bucket_idx = 0;
  };
  void build_fast_index();
  int32_t find_bucket_index_fields(std::string_view kernel, const interfaces::LayerDims& dims,
                                   interfaces::WorkStage::Device device, flyx_dtype precision,
                                   int cpu_threads, std::string_view extra_suffix = {}) const noexcept;
  const ScopeBucket* find_bucket_fields(const std::string& kernel, const interfaces::LayerDims& dims,
                                        interfaces::WorkStage::Device device, flyx_dtype precision,
                                        int cpu_threads) const;
  const ScopeBucket* find_bucket(const KernelScope& scope) const;
  const ScopeBucket* pick_stage_bucket(const std::string& kernel, const interfaces::LayerDims& dims,
                                       interfaces::WorkStage::Device device, flyx_dtype precision,
                                       int cpu_threads, int rows_hi) const;
  const ScopeBucket* pick_stage_bucket(const KernelScope& scope, int rows_hi) const;
  StageBound stage_ms_from_bucket(const ScopeBucket* bucket, const interfaces::WorkStage& stage, double axis,
                                  int cpu_threads, int query_rows, int query_ctx_lo, int query_ctx_hi,
                                  bool collect_basis, std::vector<MeasuredTimeDiff>* diffs_out,
                                  const std::string* scope_name, const std::string* cid,
                                  std::optional<int> pass_pos) const;

  const SpeedTable* speed_ = nullptr;
  BatchKind kind_ = BatchKind::single;
  std::vector<LogicalMeasurementSeries> index_;
  std::vector<ScopeBucket> scope_buckets_;
  // Sorted composite hash index over (kernel, LayerDims, device, precision) -> scope_buckets_ index.
  std::vector<CompositeBucketKey> composite_sorted_;
  // O(1) lookup by kernel name into indices of scope_buckets_ (typically 1-2 entries per kernel).
  std::unordered_map<std::string, std::vector<size_t>> kernel_bucket_index_;
  std::vector<TransferSlot> transfer_slots_;
  // Per-direction residency indexes, precomputed once (Fix-2 validated):
  // the two-rule evaluator runs over these, exactly as for kernel series.
  std::vector<std::pair<ResidencySeries::Direction, LogicalMeasurementSeries>> residency_index_;
  std::optional<LogicalMeasurementSeries> row_buffer_alloc_index_;
  std::optional<LogicalMeasurementSeries> row_buffer_free_index_;
  std::optional<LogicalMeasurementSeries> serving_row_buffer_alloc_index_;
  std::optional<LogicalMeasurementSeries> serving_row_buffer_free_index_;
};

}  // namespace flyx::plan
