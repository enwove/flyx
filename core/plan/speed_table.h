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
#include "core/plan/work_key.h"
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
  double spread_ms = 0;  // measured max_ms - min_ms spread for fixed costs (0 when unknown)
};

// Host memory class for PCIe and host staging transfers: pinned vs pageable.
enum class HostMemoryClass { pinned = 0, pageable = 1 };

// Which phase a staged sample was observed in (prefill passes or decode
// rounds). Recorded as observational data only: a series point is keyed by
// KernelScope below and never by phase, so a prefill observation can price
// an identical-scope decode stage. A same-scope time difference across
// phases is a MeasuredTimeDiff defect, not a separate scope.
enum class WorkPhase { prefill = 0, decode = 1 };

// KernelScope: the exact execution scope for a compute/kernel series point.
// Key (strict): kernel + LayerDims (exact struct equality) + device +
// dtype/precision + cpu_threads for CPU stages ONLY. placement_id,
// layer_index, timing_boundary/stage_id, and phase are NEVER part of the
// key: a point measured on layer 5 serves identical-dims layer 6, a point
// measured under candidate A serves candidate B, and a prefill point serves
// an identical decode stage. GPU kernels ignore cpu_threads (one kernel
// variant regardless of host threads); CPU stages key on it.
struct KernelScope {
  std::string kernel;  // non-empty kernel variant (empty never matches)
  interfaces::LayerDims dims;  // shared LayerDims, exact struct equality
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  flyx_dtype precision = FLYX_DT_BF16;
  int cpu_threads = 1;  // keyed for CPU stages; ignored for GPU kernels (see operator==)
  bool operator==(const KernelScope& o) const {
    if (kernel != o.kernel || device != o.device || precision != o.precision) return false;
    if (!(dims == o.dims)) return false;
    // Threads isolate CPU stages only; GPU kernels run one variant.
    if (device == interfaces::WorkStage::Device::cpu && cpu_threads != o.cpu_threads) return false;
    return true;
  }
};

// TransferScope: the exact scope for a transfer series point (Fix 1).
// direction (device / transfer kind) + HostMemoryClass. The varying axis is
// bytes; one PCIe link per GPU, so no link key.
struct TransferScope {
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::pcie_h2d;
  HostMemoryClass memory_class = HostMemoryClass::pinned;
  bool operator==(const TransferScope&) const = default;
};

// One multi-stage block measurement: the measured time of the declared stage
// set it replaces ONCE collectively (never double-counted, never split into
// per-stage times). ONLY multi-stage measurements live here: whole-layer
// blocks (all stages of one layer, with per-stage devices/kernels verified)
// and whole-pass walls (the exact full pass interval with the complete stage
// signature). Single kernel/transfer points are NOT stored here: a single
// exact point is a one-point MeasurementSeries in the ONE canonical series
// store below. Multi-stage blocks and walls cannot be series points (they span
// several stages with different work axes), so this list survives alongside
// the series store with that justification.
struct MeasuredStageSample {
  BatchKind batch = BatchKind::single;  // scope key: single vs fused_decode samples never cross-apply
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
  // Measured time interval [min_ms, max_ms] over the repeated samples (plus
  // sample_count). Every bound and price uses max_ms (conservative). With
  // sample_count < 2 the interval is a single observation with unknown noise:
  // it cannot give an upper end, convict a contradiction, or authorize.
  double min_ms = 0;
  double max_ms = 0;
  int sample_count = 0;
  std::string scope;
  // Exact observed point coordinates when a sample declares a wider span: a
  // flat MeasuredStageSample always matches ONLY its single exact observed
  // point (observed_* when set, else when min == max on both context & rows).
  std::optional<int> observed_rows;
  std::optional<int> observed_context_pos;
  std::optional<int> observed_context_end;
};

// Per-pair checks for w_lo < w_hi (Fix 2), evaluated only when BOTH points
// have sample_count >= 2 (a single sample cannot convict a contradiction).
// Rule (a) (total_time_rule_ok) breaks iff max_ms(w_hi) < min_ms(w_lo): more
// work is clearly faster, so at least one of the two points was measured
// wrong (and we cannot tell which). Rule (b) (per_unit_rule_ok) breaks iff
// min_ms(w_hi) / w_hi > max_ms(w_lo) / w_lo: per-unit time rose, a real kernel
// defect with both points real.
struct AdjacentPointCheck {
  bool total_time_rule_ok = true;
  bool per_unit_rule_ok = true;
};

// Typed 1D measurement series fixing EVERY timing input while letting
// exactly one size variable vary (`varies = rows`, `context_length`, or
// `bytes`). For compute stages (`rows` / `context_length`), scope fixes
// precision, device, kernel variant, cpu_threads (CPU stages only), and
// fixed_rows / fixed_context_pos. phase, placement_id, timing_boundary, and
// layer_index are recorded as observational data and NEVER keyed (a prefill
// point serves an identical decode stage). For transfer stages (`bytes`),
// scope fixes transfer direction (`device`: pcie_h2d, pcie_d2h, disk,
// host_ram_stage) and `host_memory_class` (pinned vs pageable). One PCIe link
// per GPU: no link key. All entries sharing identical scope keys merge into
// ONE logical series and are validated per adjacent pair (Fix 2): a rule (a)
// break excludes BOTH breaking points from bounds (healthy neighbours still
// bound the region); a rule (b) break drops only that interval's rule (b) ray
// while rule (a)'s cap stays valid. Both kinds of break are logged as
// MeasuredTimeDiff (narrower_pass).
struct MeasurementSeries {
  enum class Varies { rows = 0, context_length = 1, bytes = 2 };

  struct Point {
    int rows = 0;            // exact row count observed
    int context_pos = 0;     // exact context start observed
    int context_length = 0;  // exact history length observed (when varies == context_length)
    double work = 0;         // binding work coordinate (FLOPs where > 0, else bytes)
    double min_ms = 0;       // measured minimum over the repeats
    double max_ms = 0;       // measured maximum over the repeats (conservative bound uses this)
    int sample_count = 0;    // < 2: unknown noise; cannot bound, convict, or authorize
    double bytes = 0;        // exact byte count observed (when varies == bytes)
    int sm_clock_mhz = -1;    // device telemetry, where available
  };

  Varies varies = Varies::rows;
  BatchKind batch = BatchKind::single;  // scope key: single vs fused_decode measurements never cross-apply
  WorkPhase phase = WorkPhase::prefill;  // observational only, never keyed: KernelScope ignores phase
  flyx_dtype precision = FLYX_DT_BF16;
  std::string placement_id;  // NOT part of the scope key (diagnostic only): KernelScope ignores placement
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  std::string kernel;           // non-empty exact kernel variant (compute series)
  std::string timing_boundary;  // NOT part of the scope key (diagnostic only): KernelScope ignores stage_id
  int layer_index = -1;         // NOT part of the scope key (diagnostic only): KernelScope ignores layer_index
  int cpu_threads = 1;
  interfaces::LayerDims dims;  // compute series LayerDims (Fix 1): exact struct equality in KernelScope
  int fixed_rows = 0;         // required exact row count when varies == context_length
  int fixed_context_pos = 0;  // required exact context_pos when varies == rows
  bool context_independent = false;  // true for startup Varies::rows proven independent of context_pos
  bool rows_interpolable = false;    // true for startup Varies::context_length on a row grid
  HostMemoryClass host_memory_class = HostMemoryClass::pinned;  // transfer series memory class
  std::vector<Point> points;
};

// PCIe rates are gone (Fix 5): transfer points live as MeasurementSeries
// (Varies::bytes) points in the ONE canonical series store, priced by the
// two-rule bound. No compat shim, no second store.

// Rejects physically impossible transfer samples: positive bytes measured at
// zero or negative time contradict physics (Fix 8). Returns true where the
// point may enter the series; false with a diagnostic where it must not.
bool is_valid_transfer_point(double bytes, double ms, std::string* diagnostic);

struct SpeedTable;  // defined below (the residency insert entry precedes it)

// Residency-change measurement series (section 4): the backend's
// set_expert_residency, measured from flyx_residency_cost (bytes and ms per
// call: remaps and publication included, not raw PCIe). One series per
// direction; the move is kind-free (no batch axis).
struct ResidencySeries {
  enum class Direction { shrink = 0, grow = 1 };
  struct Point {
    double bytes = 0;
    double min_ms = 0;  // measured minimum over the repeats
    double max_ms = 0;  // measured maximum (conservative bound uses this)
    int sample_count = 0;  // < 2: unknown noise; cannot bound or authorize
    bool operator==(const Point&) const = default;
  };
  Direction direction = Direction::shrink;
  std::vector<Point> points;
  bool operator==(const ResidencySeries&) const = default;
};

// Validated insert entry for residency points (mirrors insert_measurement_series:
// physics rejection once, merge into the identical-scope series, rejected points
// skipped with a diagnostic). Returns true where the point was stored.
bool record_residency_point(SpeedTable& speed, ResidencySeries::Direction direction, double bytes, double min_ms,
                            double max_ms, int sample_count, std::string* diagnostic);

// Validated insert entry for temporary own_row_buffers alloc/free points
// (plan_lower(temporary=1) and plan_free), keyed by workspace_bytes.
bool record_row_buffer_point(SpeedTable& speed, bool is_free, double bytes, double min_ms, double max_ms,
                             int sample_count, std::string* diagnostic, bool serving = false);

// Section 5 item e: joint class-specific service evidence for concurrent host
// RAM users (CPU cold experts + PCIe H2D/D2H DMA, and concurrent H2D + D2H)
// measured at matched sizes, thread count, and host memory class.
struct ConcurrentRamProfile {
  HostMemoryClass memory_class = HostMemoryClass::pinned;
  int cpu_threads = 1;
  double probe_bytes = 0;
  // Solo baseline rates (bytes/ms):
  double cpu_solo_bytes_per_ms = 0;
  double dma_h2d_solo_bytes_per_ms = 0;
  double dma_d2h_solo_bytes_per_ms = 0;
  // Measured concurrent class-specific service rates (bytes/ms) during CPU+DMA overlap:
  double concurrent_cpu_bytes_per_ms = 0;
  double concurrent_dma_h2d_bytes_per_ms = 0;
  double concurrent_dma_d2h_bytes_per_ms = 0;
  // Measured concurrent H2D+D2H bidirectional service rates (bytes/ms):
  double concurrent_h2d_with_d2h_bytes_per_ms = 0;
  double concurrent_d2h_with_h2d_bytes_per_ms = 0;
  int sample_count = 0;
  std::string scope;
  bool operator==(const ConcurrentRamProfile&) const = default;
};

struct SpeedTable {
  uint64_t version = 0;
  // Multi-stage block measurements collected while running: whole-layer blocks
  // and whole-pass walls ONLY (see MeasuredStageSample). Single kernel and
  // transfer points live in measurement_series below, never here.
  std::vector<MeasuredStageSample> measured_block_ms;
  // The ONE canonical store for kernel and transfer points: a single exact
  // point is a one-point series. All points enter through
  // insert_measurement_series.
  std::vector<MeasurementSeries> measurement_series;
  // Measured transfer rates and fixed costs (TimeCountedBy::measurement
  // required for pricing transfer stages and switch edges).
  SpeedTableValue disk_read_bytes_per_ms;
  SpeedTableValue shared_ram_bytes_per_ms;
  SpeedTableValue copy_start_ms;
  SpeedTableValue sync_ms;
  SpeedTableValue graph_capture_ms;
  // Measured residency-change series (set_expert_residency, from
  // flyx_residency_cost): per direction, (bytes -> ms) points with the same
  // two rules as kernel/transfer series (never falls as bytes grow, per-byte
  // never rises). The move is kind-free: one series per direction for both
  // batch kinds. All points enter through record_residency_point.
  std::vector<ResidencySeries> residency_series;
  // Measured temporary own_row_buffers lifecycle (alloc on plan_lower(temporary=1),
  // free on plan_free), keyed by workspace_bytes. All points enter through
  // record_row_buffer_point.
  std::vector<int> layout_independent_prefill_widths;  // cached pre-open measurement anchors
  std::vector<ResidencySeries::Point> row_buffer_alloc_points;
  std::vector<ResidencySeries::Point> row_buffer_free_points;
  std::vector<ResidencySeries::Point> serving_row_buffer_alloc_points;
  std::vector<ResidencySeries::Point> serving_row_buffer_free_points;
  // Section 5 item e: joint class-specific concurrent CPU+DMA & H2D+D2H profiles.
  std::vector<ConcurrentRamProfile> concurrent_ram_profiles;
  // F1: whole-graph decode measurements (executor replays a captured CUDA graph
  // for these widths: 1,2,4,6,8,16 rows). C for graph widths MUST come from a
  // whole-graph measurement of that width (at open + live), never stage_sum.
  // Stage_sum is ONLY for eager widths. Keyed by placement + rows + context
  // (decode time grows with KV length); priced only on exact placement match.
  struct DecodeGraphSample {
    std::string placement_id;
    int rows = 0;
    int64_t context_pos = 0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    int sample_count = 0;
    bool operator==(const DecodeGraphSample&) const = default;
  };
  std::vector<DecodeGraphSample> measured_decode_graphs;
};

// F1: whole-graph decode measurements (executor's captured-graph replay time
// for graph widths 1,2,4,6,8,16 rows). Validated insert + exact-match lookup.
// Merges into the identical (placement_id, rows, context_pos) entry by
// min/max (running median approximated by min; sample_count accumulates).
bool record_decode_graph_point(SpeedTable& speed, const std::string& placement_id, int rows, int64_t context_pos,
                               double min_ms, double max_ms, int sample_count, std::string* diagnostic);
// Exact-match lookup for pricing: same placement, rows, and context_pos within
// tolerance (decode time grows slowly with KV; require exact rows + placement,
// context within 2K positions — validated by F1 gate at 2K and 32K).
const SpeedTable::DecodeGraphSample* find_decode_graph(const SpeedTable& speed, const std::string& placement_id,
                                                       int rows, int64_t context_pos);

// Inserts one MeasurementSeries entry's points into the ONE canonical series
// store (Fix 5). The single validated insert entry for ALL kernel and transfer
// points: every point passes through here, where Fix 8's bytes > 0 && ms <= 0
// rejection runs once (no second check at lookup). Valid points merge into the
// entry with the identical scope key (or start a new entry); rejected points
// are skipped with a diagnostic and can never authorize or infer a bound.
// Returns true where at least one point was stored.
bool insert_measurement_series(SpeedTable& speed, const MeasurementSeries& entry, std::string* diagnostic);

// Rule (a)/(b) contradiction pair recorded while validating one logical series.
struct SeriesContradiction {
  MeasurementSeries::Point lo;
  MeasurementSeries::Point hi;
  double ratio = 0;
};

// One canonical logical measurement series per unique scope key (merging all
// MeasurementSeries entries sharing that scope key) and validated per adjacent
// pair under physical rules (a) and (b) (Fix 2).
struct LogicalMeasurementSeries {
  MeasurementSeries::Varies varies = MeasurementSeries::Varies::rows;
  BatchKind batch = BatchKind::single;  // scope key: kinds never merge
  WorkPhase phase = WorkPhase::prefill;  // observational only, never keyed: KernelScope ignores phase
  flyx_dtype precision = FLYX_DT_BF16;
  std::string placement_id;  // diagnostic only, never part of the scope key
  interfaces::WorkStage::Device device = interfaces::WorkStage::Device::gpu;
  std::string kernel;
  std::string timing_boundary;  // diagnostic only, never part of the scope key
  int layer_index = -1;         // diagnostic only, never part of the scope key
  int cpu_threads = 1;
  interfaces::LayerDims dims;  // KernelScope LayerDims (compute series)
  int fixed_rows = 0;
  int fixed_context_pos = 0;
  bool context_independent = false;
  bool rows_interpolable = false;
  HostMemoryClass host_memory_class = HostMemoryClass::pinned;
  std::vector<MeasurementSeries::Point> raw;
  std::vector<MeasurementSeries::Point> points;  // sorted by work ascending, deduplicated
  // Per-point exclusion from bounds (rule (a) break excludes BOTH breaking
  // points; excluded points cannot bound, not even exactly). Same size as
  // points; a point excluded from bounds is never used for any bound.
  std::vector<char> excluded;
  // Per-interval rule (b) ray drops (size points.size() - 1 where points >= 2):
  // a dropped interval keeps rule (a)'s cap but loses the rule (b) ray.
  std::vector<char> interval_b_dropped;
  // Precomputed healthy bounding point indices (non-excluded, sample_count >= 2,
  // positive finite work) so evaluate_two_rule_series_bound performs zero heap
  // allocations on lookup.
  std::vector<size_t> healthy_indices;
  std::vector<SeriesContradiction> contradictions;
};

// Merges all SpeedTable measurement_series into exactly ONE logical series
// per unique scope key and validates rules (a) and (b) across all points in
// each scope.
std::vector<LogicalMeasurementSeries> build_measurement_series_index(const SpeedTable& speed);

struct TwoRuleSeriesBound {
  bool ok = false;
  double bound_ms = 0;  // conservative bound: max_ms of the providing point(s)
  double noise_ms = 0;  // min-max spread of the measured point(s) this bound is read from
  double linear_interp_ms = 0;
  int sample_count = 0;  // >= 2 always (single samples never bound)
  double min_ms = 0;     // providing point's measured interval (diagnosis)
  double max_ms = 0;
  double seg_w_lo = 0;  // closed affine segment [seg_w_lo, seg_w_hi] on which bound_ms & noise_ms are affine
  double seg_w_hi = 0;
  int seg_tag = 0;      // 1 = exact point, 2 = rule(b) linear ray, 3 = rule(a) flat cap
  std::string basis;
};

// Evaluates the conservative two-rule upper bound on a validated logical series
// for work coordinate `w` (FLOPs or bytes), using healthy points with
// sample_count >= 2 and honoring per-interval rule (b) drops. Returns
// ok = false if no healthy bounding points exist or `w <= 0`.
TwoRuleSeriesBound evaluate_two_rule_series_bound(const LogicalMeasurementSeries& ls, double w,
                                                  bool build_basis = true);

// Logical bytes of one element of a dtype (weights and activations).
double dtype_bytes(int32_t dtype);

}  // namespace flyx::plan
