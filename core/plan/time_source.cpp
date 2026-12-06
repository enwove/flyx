// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Time source (2D offload, L1): definitions. See time_source.h.
#include "core/plan/time_source.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace flyx::plan {
namespace {

std::string scope_text(const KernelScope& scope, double axis) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "kernel=%s device=%s precision=%d threads=%d axis=%.6g",
                scope.kernel.empty() ? "<empty>" : scope.kernel.c_str(), device_name(scope.device),
                int(scope.precision), scope.cpu_threads, axis);
  return buf;
}

std::string transfer_text(const char* what, interfaces::WorkStage::Device device, HostMemoryClass mem,
                          double bytes) {
  char buf[192];
  std::snprintf(buf, sizeof(buf), "%s: device=%s memory=%s bytes=%.6g", what, device_name(device),
                mem == HostMemoryClass::pinned ? "pinned" : "pageable", bytes);
  return buf;
}

bool work_near(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(1.0, b); }

// Proves whether `hi_ls(w) >= lo_ls(w)` for ALL real work values w > 0 under
// two-rule bounds. Since each series' two-rule upper bound is piecewise linear
// with kinks only at its healthy measured points and rule-(a)/(b) intersections,
// checking 0+, +inf ray slope, and every critical point is necessary and sufficient.
bool series_dominates(const LogicalMeasurementSeries& lo_ls, const LogicalMeasurementSeries& hi_ls) {
  if (lo_ls.healthy_indices.empty() || hi_ls.healthy_indices.empty()) return false;
  // Fast path: identical healthy (work, max_ms) points (e.g. context-independent GEMM).
  if (lo_ls.healthy_indices.size() == hi_ls.healthy_indices.size()) {
    bool identical = true;
    for (size_t i = 0; i < lo_ls.healthy_indices.size(); ++i) {
      const auto& a = lo_ls.raw[lo_ls.healthy_indices[i]];
      const auto& b = hi_ls.raw[hi_ls.healthy_indices[i]];
      if (!work_near(a.work, b.work) || std::fabs(a.max_ms - b.max_ms) > 1e-12 * std::max(1.0, a.max_ms)) {
        identical = false;
        break;
      }
    }
    if (identical) return true;
  }

  const auto& lo_first = lo_ls.raw[lo_ls.healthy_indices.front()];
  const auto& hi_first = hi_ls.raw[hi_ls.healthy_indices.front()];
  const auto& lo_last = lo_ls.raw[lo_ls.healthy_indices.back()];
  const auto& hi_last = hi_ls.raw[hi_ls.healthy_indices.back()];
  // Left tail (w -> 0+): rule (a) cap.
  if (hi_first.max_ms + 1e-12 * std::max(1.0, lo_first.max_ms) < lo_first.max_ms) return false;
  // Right tail (w -> +inf): rule (b) asymptotic ray slope.
  const double lo_slope = lo_last.work > 0 ? (lo_last.max_ms / lo_last.work) : 0.0;
  const double hi_slope = hi_last.work > 0 ? (hi_last.max_ms / hi_last.work) : 0.0;
  if (hi_slope + 1e-12 * std::max(1.0, lo_slope) < lo_slope) return false;

  auto check_at = [&](double w) -> bool {
    if (!(w > 0) || !std::isfinite(w)) return true;
    const TwoRuleSeriesBound a = evaluate_two_rule_series_bound(lo_ls, w, false);
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(hi_ls, w, false);
    if (!a.ok || !b.ok) return false;
    return b.bound_ms + 1e-12 * std::max(1.0, a.bound_ms) >= a.bound_ms;
  };
  auto check_series_kinks = [&](const LogicalMeasurementSeries& ls) -> bool {
    for (size_t i = 0; i < ls.healthy_indices.size(); ++i) {
      const auto& p = ls.raw[ls.healthy_indices[i]];
      if (!check_at(p.work)) return false;
      if (i + 1 < ls.healthy_indices.size()) {
        const auto& q = ls.raw[ls.healthy_indices[i + 1]];
        if (p.max_ms > 0 && p.work > 0) {
          const double w_kink = q.max_ms * p.work / p.max_ms;
          if (w_kink > p.work && w_kink < q.work && !check_at(w_kink)) return false;
        }
      }
    }
    return true;
  };
  return check_series_kinks(lo_ls) && check_series_kinks(hi_ls);
}

// Merges contiguous healthy fixed-axis entries into inclusive [lo, hi] intervals
// inside which EVERY adjacent step (coord -> coord + 1) is provably non-decreasing
// for all work values w > 0. Any non-monotone drop breaks the interval so
// PlanTable::build places an edge and never eliminates a competitor across a spike.
std::vector<std::pair<int, int>> build_monotone_intervals(const std::vector<std::pair<int, size_t>>& entries,
                                                          const std::vector<LogicalMeasurementSeries>& index) {
  std::vector<std::pair<int, int>> out;
  // Filter to unique coordinates with a single healthy series; duplicate coords
  // break intervals conservatively so corners are checked directly.
  struct HealthyCoord {
    int coord = 0;
    size_t idx = 0;
    bool unique = true;
  };
  std::vector<HealthyCoord> healthy;
  for (const auto& [coord, idx] : entries) {
    if (index[idx].healthy_indices.empty()) continue;
    if (!healthy.empty() && healthy.back().coord == coord) {
      healthy.back().unique = false;
    } else {
      healthy.push_back(HealthyCoord{coord, idx, true});
    }
  }
  if (healthy.empty()) return out;
  int iv_lo = healthy[0].coord;
  int iv_hi = healthy[0].coord;
  for (size_t i = 1; i < healthy.size(); ++i) {
    const bool adjacent = (healthy[i].coord == iv_hi + 1);
    const bool mono = adjacent && healthy[i - 1].unique && healthy[i].unique &&
                      series_dominates(index[healthy[i - 1].idx], index[healthy[i].idx]);
    if (mono) {
      iv_hi = healthy[i].coord;
    } else {
      out.emplace_back(iv_lo, iv_hi);
      iv_lo = iv_hi = healthy[i].coord;
    }
  }
  out.emplace_back(iv_lo, iv_hi);
  return out;
}

bool range_covered(const std::vector<std::pair<int, int>>& intervals, int lo, int hi) {
  if (lo > hi) return true;
  for (const auto& [a, b] : intervals) {
    if (a <= lo && hi <= b) return true;
  }
  return false;
}

}  // namespace

const char* TimeSource::implementation_name() { return "two_rule_bound_over_measured_series"; }

std::vector<LogicalMeasurementSeries> filter_series_for_kind(const SpeedTable& speed, BatchKind kind) {
  std::vector<LogicalMeasurementSeries> index = build_measurement_series_index(speed);
  index.erase(std::remove_if(index.begin(), index.end(),
                             [kind](const LogicalMeasurementSeries& ls) { return ls.batch != kind; }),
              index.end());
  return index;
}

std::vector<MeasuredStageSample> filter_blocks_for_kind(const SpeedTable& speed, BatchKind kind) {
  std::vector<MeasuredStageSample> out;
  for (const auto& s : speed.measured_block_ms) {
    if (s.batch == kind) out.push_back(s);
  }
  return out;
}

void TimeSource::build_fast_index() {
  scope_buckets_.clear();
  transfer_slots_.clear();
  for (size_t i = 0; i < index_.size(); ++i) {
    const auto& ls = index_[i];
    if (ls.raw.empty()) continue;
    if (ls.varies == MeasurementSeries::Varies::bytes) {
      const HostMemoryClass mc =
          (ls.device == interfaces::WorkStage::Device::disk) ? HostMemoryClass::pinned : ls.host_memory_class;
      transfer_slots_.push_back(TransferSlot{ls.device, mc, i});
      continue;
    }
    if (ls.kernel.empty()) continue;
    const KernelScope ks{ls.kernel, ls.dims, ls.device, ls.precision, ls.cpu_threads};
    ScopeBucket* bucket = nullptr;
    for (auto& b : scope_buckets_) {
      if (b.scope == ks) {
        bucket = &b;
        break;
      }
    }
    if (!bucket) {
      scope_buckets_.push_back(ScopeBucket{ks, {}, {}, {}, {}});
      bucket = &scope_buckets_.back();
    }
    if (ls.varies == MeasurementSeries::Varies::rows) {
      if (ls.fixed_context_pos >= 0) bucket->rows_by_ctx.emplace_back(ls.fixed_context_pos, i);
    } else {
      if (ls.fixed_rows > 0) bucket->ctx_by_rows.emplace_back(ls.fixed_rows, i);
    }
  }
  for (auto& b : scope_buckets_) {
    std::sort(b.rows_by_ctx.begin(), b.rows_by_ctx.end());
    std::sort(b.ctx_by_rows.begin(), b.ctx_by_rows.end());
    b.healthy_ctx_intervals = build_monotone_intervals(b.rows_by_ctx, index_);
    b.healthy_row_intervals = build_monotone_intervals(b.ctx_by_rows, index_);
  }
}

const TimeSource::ScopeBucket* TimeSource::find_bucket(const KernelScope& scope) const {
  for (const auto& b : scope_buckets_) {
    if (b.scope == scope) return &b;
  }
  return nullptr;
}

TimeSource::TimeSource(const SpeedTable& speed, BatchKind kind) : speed_(&speed), kind_(kind) {
  index_ = filter_series_for_kind(speed, kind);
  build_fast_index();
  // Residency indexes: one single-entry table per direction, so the scope can
  // never collide with a transfer series; Fix-2 validation and the two-rule
  // evaluator then run exactly as for kernel/transfer series.
  for (const auto& series : speed.residency_series) {
    MeasurementSeries entry;
    entry.varies = MeasurementSeries::Varies::bytes;
    entry.batch = kind;
    entry.device = interfaces::WorkStage::Device::host_ram_stage;
    entry.host_memory_class = HostMemoryClass::pinned;
    for (const auto& p : series.points) {
      MeasurementSeries::Point pt;
      pt.bytes = p.bytes;
      pt.work = p.bytes;
      pt.min_ms = p.min_ms;
      pt.max_ms = p.max_ms;
      pt.sample_count = p.sample_count;
      entry.points.push_back(pt);
    }
    SpeedTable one;
    one.measurement_series.push_back(std::move(entry));
    std::vector<LogicalMeasurementSeries> idx = build_measurement_series_index(one);
    if (!idx.empty())
      residency_index_.emplace_back(series.direction, std::move(idx.front()));
    else {
      residency_index_.emplace_back(series.direction, LogicalMeasurementSeries{});
    }
  }
}

StageBound TimeSource::stage_ms(const interfaces::WorkStage& stage, double axis, int cpu_threads, int query_rows,
                                int query_ctx_lo, int query_ctx_hi, bool collect_basis,
                                std::vector<MeasuredTimeDiff>* diffs_out, const std::string* scope_name,
                                const std::string* cid, std::optional<int> pass_pos) const {
  StageBound out;
  if (!(axis > 0) || !std::isfinite(axis)) {
    const KernelScope ks{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
    out.missing = "unmeasured scope: non-positive or non-finite work axis (" + scope_text(ks, axis) + ")";
    return out;
  }
  if (stage.kernel.empty()) {
    const KernelScope ks{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
    out.missing = "unmeasured scope: stage " + scope_text(ks, axis);
    return out;
  }
  const KernelScope ks{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
  const ScopeBucket* bucket = find_bucket(ks);
  if (!bucket) {
    out.missing = "unmeasured scope: stage " + scope_text(ks, axis);
    return out;
  }

  WorkBoundResult exact_res;
  WorkBoundResult bound_res;
  auto check_series = [&](const LogicalMeasurementSeries& ls) {
    if (diffs_out && scope_name && cid) {
      for (const auto& c : ls.contradictions) {
        emit_work_contradiction(diffs_out, *scope_name, *cid, pass_pos, stage.stage_id, c.lo, c.hi, c.ratio);
      }
    }
    for (size_t pi = 0; pi < ls.points.size(); ++pi) {
      const auto& p = ls.points[pi];
      if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
      const bool shape_exact = (ls.varies == MeasurementSeries::Varies::rows)
                                   ? (p.rows == query_rows && p.context_pos == query_ctx_lo)
                                   : (p.rows == query_rows && p.context_pos == query_ctx_lo &&
                                      (p.context_length <= 0 || p.context_length == query_ctx_lo ||
                                       p.context_length == query_ctx_hi));
      if (shape_exact && work_near(p.work, axis)) {
        if (!exact_res.found || p.max_ms > exact_res.ms) {
          exact_res.has_series = true;
          exact_res.found = true;
          exact_res.is_bound = false;
          exact_res.ms = p.max_ms;
          exact_res.work = p.work;
          exact_res.sample_count = p.sample_count;
          exact_res.min_ms = p.min_ms;
          exact_res.max_ms = p.max_ms;
        }
      }
    }
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, axis, collect_basis);
    if (b.ok) {
      if (!bound_res.found || b.bound_ms < bound_res.ms) {
        bound_res.has_series = true;
        bound_res.found = true;
        bound_res.is_bound = true;
        bound_res.ms = b.bound_ms;
        bound_res.work = axis;
        bound_res.linear_interp_ms = b.linear_interp_ms;
        if (collect_basis) bound_res.bound_from_samples = b.basis;
        bound_res.sample_count = b.sample_count;
        bound_res.min_ms = b.min_ms;
        bound_res.max_ms = b.max_ms;
      }
    }
  };

  // O(log N) binary search in rows_by_ctx for query_ctx_lo.
  {
    auto it = std::lower_bound(
        bucket->rows_by_ctx.begin(), bucket->rows_by_ctx.end(), query_ctx_lo,
        [](const std::pair<int, size_t>& entry, int val) { return entry.first < val; });
    for (; it != bucket->rows_by_ctx.end() && it->first == query_ctx_lo; ++it) {
      check_series(index_[it->second]);
    }
  }
  // O(log N) binary search in ctx_by_rows for query_rows.
  {
    auto it = std::lower_bound(
        bucket->ctx_by_rows.begin(), bucket->ctx_by_rows.end(), query_rows,
        [](const std::pair<int, size_t>& entry, int val) { return entry.first < val; });
    for (; it != bucket->ctx_by_rows.end() && it->first == query_rows; ++it) {
      check_series(index_[it->second]);
    }
  }

  const WorkBoundResult* win = exact_res.found ? &exact_res : (bound_res.found ? &bound_res : nullptr);
  if (!win) {
    out.missing = "unmeasured scope: stage " + scope_text(ks, axis);
    return out;
  }
  out.ok = true;
  out.ms = win->ms;
  out.min_ms = win->min_ms;
  out.linear_interp_ms = win->linear_interp_ms;
  out.is_bound = win->is_bound;
  out.sample_count = win->sample_count;
  if (collect_basis) out.basis = win->bound_from_samples;
  return out;
}

StageBound TimeSource::stage_ms(const KernelScope& scope, double axis, int query_rows, int query_context_pos,
                                bool collect_basis) const {
  interfaces::WorkStage stage;
  stage.device = scope.device;
  stage.precision = scope.precision;
  stage.kernel = scope.kernel;
  stage.bytes = axis;
  stage.flops = axis;
  stage.dims = scope.dims;
  return stage_ms(stage, axis, scope.cpu_threads, query_rows, query_context_pos, query_context_pos, collect_basis);
}

TransferBound TimeSource::transfer_ms(interfaces::WorkStage::Device direction, HostMemoryClass memory_class,
                                      double bytes, bool collect_basis, std::vector<MeasuredTimeDiff>* diffs_out,
                                      const std::string* scope_name, const std::string* cid,
                                      std::optional<int> pass_pos, const std::string* stage_id,
                                      const DiagnosticPeakRates* peaks) const {
  TransferBound out;
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (bytes == 0) {
      out.ok = true;
      out.ms = 0;
      return out;
    }
    out.missing = "unmeasured scope: non-positive or non-finite transfer bytes (" +
                  transfer_text("transfer", direction, memory_class, bytes) + ")";
    return out;
  }
  const HostMemoryClass want_mc =
      (direction == interfaces::WorkStage::Device::disk) ? HostMemoryClass::pinned : memory_class;
  const double phys_floor = peaks ? physical_min_transfer_ms(bytes, *peaks) : 0.0;
  auto check_physical = [&](double ms, int sample_count) -> bool {
    if (phys_floor > 0 && ms < phys_floor - 1e-9) {
      if (diffs_out && scope_name && cid && stage_id) {
        emit_physical_min_diff(diffs_out, *scope_name, *cid, pass_pos, *stage_id, phys_floor, ms, sample_count);
      }
      out.physical_violation = true;
      return false;
    }
    return true;
  };
  for (const auto& slot : transfer_slots_) {
    if (slot.device != direction || slot.mem_class != want_mc) continue;
    const auto& ls = index_[slot.index];
    out.has_series = true;
    if (diffs_out && scope_name && cid && stage_id) {
      for (const auto& c : ls.contradictions) {
        emit_work_contradiction(diffs_out, *scope_name, *cid, pass_pos, *stage_id, c.lo, c.hi, c.ratio);
      }
    }
    double exact_ms = -1.0;
    int exact_count = 0;
    for (size_t pi = 0; pi < ls.points.size(); ++pi) {
      const auto& p = ls.points[pi];
      if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
      if (work_near(p.bytes, bytes) && p.max_ms > exact_ms) {
        exact_ms = p.max_ms;
        exact_count = p.sample_count;
      }
    }
    if (exact_ms >= 0.0) {
      if (!check_physical(exact_ms, exact_count)) return out;
      out.ok = true;
      out.is_bound = false;
      out.ms = exact_ms;
      out.sample_count = exact_count;
      return out;
    }
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes, collect_basis);
    if (b.ok) {
      if (!check_physical(b.bound_ms, b.sample_count)) return out;
      out.ok = true;
      out.is_bound = true;
      out.ms = b.bound_ms;
      out.sample_count = b.sample_count;
      out.linear_interp_ms = b.linear_interp_ms;
      if (collect_basis) out.basis = b.basis;
      return out;
    }
  }
  if (collect_basis) {
    out.missing = "unmeasured scope: transfer " + transfer_text("transfer", direction, memory_class, bytes);
  }
  return out;
}

TransferBound TimeSource::pcie_transfer_ms(interfaces::WorkStage::Device direction, HostMemoryClass memory_class,
                                           double bytes, bool collect_basis,
                                           std::vector<MeasuredTimeDiff>* diffs_out, const std::string* scope_name,
                                           const std::string* cid, std::optional<int> pass_pos,
                                           const std::string* stage_id, const DiagnosticPeakRates* peaks) const {
  using Device = interfaces::WorkStage::Device;
  if (direction != Device::pcie_h2d && direction != Device::pcie_d2h) {
    TransferBound out;
    out.missing = "unmeasured scope: pcie_transfer_ms needs a PCIe direction (" +
                  transfer_text("pcie_transfer", direction, memory_class, bytes) + ")";
    return out;
  }
  TransferBound out = transfer_ms(direction, memory_class, bytes, collect_basis, diffs_out, scope_name, cid,
                                  pass_pos, stage_id, peaks);
  if (!out.ok && !out.physical_violation && out.missing.empty() && collect_basis) {
    out.missing = "unmeasured scope: transfer " + transfer_text("pcie_transfer", direction, memory_class, bytes);
  }
  return out;
}

TransferBound TimeSource::residency_change_ms(ResidencySeries::Direction direction, double bytes,
                                              bool collect_basis) const {
  TransferBound out;
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (bytes == 0) {
      out.ok = true;
      out.ms = 0;
      return out;
    }
    out.missing = "unmeasured scope: non-positive or non-finite residency bytes";
    return out;
  }
  const LogicalMeasurementSeries* ls = nullptr;
  for (const auto& [dir, series] : residency_index_) {
    if (dir == direction) {
      ls = &series;
      break;
    }
  }
  const char* name = direction == ResidencySeries::Direction::shrink ? "shrink" : "grow";
  if (!ls) {
    out.missing = std::string("unmeasured scope: residency_change_ms has no ") + name + " series";
    return out;
  }
  const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(*ls, bytes, collect_basis);
  if (!b.ok) {
    out.missing = std::string("unmeasured scope: residency_change_ms ") + name +
                  " series has no boundable point for these bytes (need sample_count >= 2)";
    return out;
  }
  out.ok = true;
  out.ms = b.bound_ms;
  out.sample_count = b.sample_count;
  if (collect_basis) out.basis = b.basis;
  return out;
}

TransferBound TimeSource::graph_capture_ms(bool collect_basis) const {
  TransferBound out;
  if (!speed_ || !is_measured_fixed_cost(speed_->graph_capture_ms)) {
    out.missing = "unmeasured scope: fixed cost graph_capture_ms";
    return out;
  }
  out.ok = true;
  out.ms = speed_->graph_capture_ms.value;
  out.sample_count = speed_->graph_capture_ms.sample_count;
  if (collect_basis) out.basis = "measured fixed cost";
  return out;
}

bool TimeSource::has_continuous_stage_coverage(const KernelScope& scope, int ctx_lo, int ctx_hi, int rows_lo,
                                               int rows_hi) const {
  const ScopeBucket* b = find_bucket(scope);
  if (!b) return false;
  if (range_covered(b->healthy_ctx_intervals, ctx_lo, ctx_hi)) return true;
  if (range_covered(b->healthy_row_intervals, rows_lo, rows_hi)) return true;
  return false;
}

bool TimeSource::has_transfer_coverage(interfaces::WorkStage::Device direction, HostMemoryClass memory_class) const {
  const HostMemoryClass want_mc =
      (direction == interfaces::WorkStage::Device::disk) ? HostMemoryClass::pinned : memory_class;
  for (const auto& slot : transfer_slots_) {
    if (slot.device == direction && slot.mem_class == want_mc) {
      return !index_[slot.index].healthy_indices.empty();
    }
  }
  if (direction == interfaces::WorkStage::Device::disk && speed_) {
    return is_measured_transfer_rate(speed_->disk_read_bytes_per_ms);
  }
  if (direction == interfaces::WorkStage::Device::host_ram_stage && speed_) {
    return is_measured_transfer_rate(speed_->shared_ram_bytes_per_ms);
  }
  return false;
}

std::vector<std::pair<int, int>> TimeSource::coverage_ctx_intervals() const {
  std::vector<std::pair<int, int>> out;
  for (const auto& b : scope_buckets_) {
    for (const auto& iv : b.healthy_ctx_intervals) out.push_back(iv);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<std::pair<int, int>> TimeSource::coverage_row_intervals() const {
  std::vector<std::pair<int, int>> out;
  for (const auto& b : scope_buckets_) {
    for (const auto& iv : b.healthy_row_intervals) out.push_back(iv);
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

}  // namespace flyx::plan
