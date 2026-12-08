// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Time source (2D offload, L1): definitions. See time_source.h.
#include "core/plan/time_source.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace flyx::plan {
namespace {

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  return h * 1099511628211ull;
}

uint64_t hash_double_norm(uint64_t h, double d) noexcept {
  if (d == 0.0) d = 0.0;  // normalize -0.0
  uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return fnv1a_mix(h, u);
}

uint64_t hash_scope_fields(std::string_view kernel, const interfaces::LayerDims& d,
                           interfaces::WorkStage::Device device, flyx_dtype precision,
                           std::string_view extra_suffix = {}) noexcept {
  uint64_t h = 14695981039346656037ull;
  for (unsigned char c : kernel) h = fnv1a_mix(h, c);
  for (unsigned char c : extra_suffix) h = fnv1a_mix(h, c);
  h = fnv1a_mix(h, uint64_t(static_cast<int>(device)));
  h = fnv1a_mix(h, uint64_t(static_cast<int>(precision)));
  h = fnv1a_mix(h, uint64_t(d.hidden));
  h = fnv1a_mix(h, uint64_t(d.inter));
  h = fnv1a_mix(h, uint64_t(d.n_heads));
  h = fnv1a_mix(h, uint64_t(d.n_kv));
  h = fnv1a_mix(h, uint64_t(d.head_dim));
  h = fnv1a_mix(h, uint64_t(d.sliding_window));
  h = fnv1a_mix(h, uint64_t(d.attn_gate));
  h = fnv1a_mix(h, uint64_t(d.qsa_sink));
  h = fnv1a_mix(h, uint64_t(d.qsa_keep));
  h = fnv1a_mix(h, uint64_t(d.qsa_group));
  h = fnv1a_mix(h, uint64_t(d.qsa_index_heads));
  h = fnv1a_mix(h, uint64_t(d.qsa_index_dim));
  h = fnv1a_mix(h, uint64_t(d.recurrent ? 1 : 0));
  h = fnv1a_mix(h, uint64_t(d.gdn_nk));
  h = fnv1a_mix(h, uint64_t(d.gdn_nv));
  h = fnv1a_mix(h, uint64_t(d.gdn_dk));
  h = fnv1a_mix(h, uint64_t(d.gdn_dv));
  h = fnv1a_mix(h, uint64_t(d.gdn_conv));
  h = fnv1a_mix(h, uint64_t(d.n_experts));
  h = fnv1a_mix(h, uint64_t(d.top_k));
  h = fnv1a_mix(h, uint64_t(d.expert_inter));
  h = fnv1a_mix(h, uint64_t(d.shared_inter));
  h = fnv1a_mix(h, uint64_t(d.hc ? 1 : 0));
  h = fnv1a_mix(h, uint64_t(d.hc_streams));
  h = fnv1a_mix(h, uint64_t(d.hc_rank));
  h = fnv1a_mix(h, uint64_t(d.hc_wide));
  h = fnv1a_mix(h, uint64_t(d.has_ple ? 1 : 0));
  h = fnv1a_mix(h, uint64_t(d.ple_embed));
  h = hash_double_norm(h, d.ple_table_row_bytes);
  h = hash_double_norm(h, d.attn_qkv_bytes);
  h = hash_double_norm(h, d.attn_o_bytes);
  h = hash_double_norm(h, d.attn_index_bytes);
  h = hash_double_norm(h, d.dense_ffn_bytes);
  h = hash_double_norm(h, d.moe_router_bytes);
  h = hash_double_norm(h, d.moe_expert_one_bytes);
  h = hash_double_norm(h, d.moe_shared_bytes);
  h = hash_double_norm(h, d.gdn_proj_bytes);
  h = hash_double_norm(h, d.gdn_conv_bytes);
  h = hash_double_norm(h, d.gdn_out_bytes);
  h = hash_double_norm(h, d.hc_mix_bytes);
  h = hash_double_norm(h, d.ple_bytes);
  h = fnv1a_mix(h, uint64_t(d.weight_storage_block));
  h = fnv1a_mix(h, uint64_t(d.residual_bank_depth));
  h = fnv1a_mix(h, uint64_t(d.loop_bank_depth));
  h = fnv1a_mix(h, uint64_t(d.loop_rank));
  return h;
}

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

// Exact piecewise-linear evaluation of a LogicalMeasurementSeries over any
// open interval (a, b) containing ZERO healthy measured points and ZERO
// rule-(a)/(b) intersection kinks of `ls`. Mirrors speed_table.cpp's
// evaluate_two_rule_series_bound rules bit-for-bit without epsilon probing.
struct SeriesAffineSeg {
  bool ok = false;
  double slope = 0.0;
  double intercept = 0.0;
  double eval(double w) const { return slope * w + intercept; }
};

bool is_interval_b_dropped(const LogicalMeasurementSeries& ls, size_t a, size_t b) {
  for (size_t k = 0; k + 1 < ls.points.size(); ++k) {
    if (k < ls.interval_b_dropped.size() && ls.interval_b_dropped[k] &&
        work_near(ls.points[k].work, ls.points[a].work) &&
        work_near(ls.points[k + 1].work, ls.points[b].work)) {
      return true;
    }
  }
  return false;
}

SeriesAffineSeg open_interval_segment(const LogicalMeasurementSeries& ls, double a, double b) {
  SeriesAffineSeg seg;
  const auto& h = ls.healthy_indices;
  if (h.empty() || !(b > a) || !std::isfinite(a) || !std::isfinite(b)) return seg;
  const double mid = 0.5 * (a + b);
  const auto& first = ls.points[h.front()];
  const auto& last = ls.points[h.back()];
  // Section 5 Build Step 5: never extrapolate outside [first.work, last.work].
  if (mid < first.work || mid > last.work) {
    return seg;
  }
  for (size_t k = 0; k + 1 < h.size(); ++k) {
    const size_t loi = h[k];
    const size_t hii = h[k + 1];
    const auto& lo = ls.points[loi];
    const auto& hi = ls.points[hii];
    if (lo.work < mid && mid < hi.work) {
      const bool dropped = is_interval_b_dropped(ls, loi, hii);
      if (dropped || !(lo.work > 0)) {
        seg.ok = true;
        seg.slope = 0.0;
        seg.intercept = hi.max_ms;
        return seg;
      }
      const double bound_a = hi.max_ms;
      const double bound_b = lo.max_ms * (mid / lo.work);
      seg.ok = true;
      if (bound_b < bound_a) {
        seg.slope = lo.max_ms / lo.work;
        seg.intercept = 0.0;
      } else {
        seg.slope = 0.0;
        seg.intercept = hi.max_ms;
      }
      return seg;
    }
  }
  return seg;
}

std::optional<double> exact_or_bound_at(const LogicalMeasurementSeries& ls, double w) {
  if (!(w > 0) || !std::isfinite(w)) return std::nullopt;
  // Exact non-excluded point priority (mirrors TimeSource::stage_ms exact_res).
  double exact_ms = -1.0;
  for (size_t pi = 0; pi < ls.points.size(); ++pi) {
    if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
    if (work_near(ls.points[pi].work, w) && ls.points[pi].max_ms > exact_ms) {
      exact_ms = ls.points[pi].max_ms;
    }
  }
  if (exact_ms >= 0.0) return exact_ms;
  const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, w, false);
  if (!b.ok) return std::nullopt;
  return b.bound_ms;
}

// Proves whether `hi_ls(w) >= lo_ls(w)` for ALL real work values w > 0 under
// exact-point priority and two-rule bounds, including left/right jump
// discontinuities when rule (b) is discarded on an interval.
bool series_dominates(const LogicalMeasurementSeries& lo_ls, const LogicalMeasurementSeries& hi_ls) {
  if (lo_ls.healthy_indices.empty() || hi_ls.healthy_indices.empty()) return false;
  // Fast path: identical non-excluded points and identical interval_b_dropped flags.
  if (lo_ls.points.size() == hi_ls.points.size() && lo_ls.healthy_indices == hi_ls.healthy_indices &&
      lo_ls.excluded == hi_ls.excluded && lo_ls.interval_b_dropped == hi_ls.interval_b_dropped) {
    bool identical = true;
    for (size_t i = 0; i < lo_ls.points.size(); ++i) {
      if (i < lo_ls.excluded.size() && lo_ls.excluded[i]) continue;
      const auto& a = lo_ls.points[i];
      const auto& b = hi_ls.points[i];
      if (!work_near(a.work, b.work) || std::fabs(a.max_ms - b.max_ms) > 1e-12 * std::max(1.0, a.max_ms)) {
        identical = false;
        break;
      }
    }
    if (identical) return true;
  }

  // Collect the sorted unique union of ALL critical work coordinates from BOTH
  // series: every non-excluded measured point (where exact-point lookup or a
  // jump discontinuity can occur) plus every rule-(a)/(b) kink inside an
  // undropped healthy interval.
  std::vector<double> crit;
  auto collect_crit = [&](const LogicalMeasurementSeries& ls) {
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      if (ls.points[i].work > 0 && std::isfinite(ls.points[i].work)) {
        crit.push_back(ls.points[i].work);
      }
    }
    const auto& h = ls.healthy_indices;
    for (size_t k = 0; k + 1 < h.size(); ++k) {
      const size_t loi = h[k], hii = h[k + 1];
      if (is_interval_b_dropped(ls, loi, hii)) continue;
      const auto& p = ls.points[loi];
      const auto& q = ls.points[hii];
      if (p.max_ms > 0 && p.work > 0) {
        const double w_kink = q.max_ms * p.work / p.max_ms;
        if (w_kink > p.work && w_kink < q.work && std::isfinite(w_kink)) {
          crit.push_back(w_kink);
        }
      }
    }
  };
  collect_crit(lo_ls);
  collect_crit(hi_ls);
  if (crit.empty()) return false;
  std::sort(crit.begin(), crit.end());
  {
    std::vector<double> uniq;
    uniq.reserve(crit.size());
    for (double x : crit) {
      if (uniq.empty() || !work_near(uniq.back(), x)) uniq.push_back(x);
    }
    crit = std::move(uniq);
  }

  auto dominates_val = [](double lo_v, double hi_v) {
    return hi_v + 1e-12 * std::max(1.0, lo_v) >= lo_v;
  };

  const double lo_first = lo_ls.points[lo_ls.healthy_indices.front()].work;
  const double lo_last = lo_ls.points[lo_ls.healthy_indices.back()].work;
  const double hi_first = hi_ls.points[hi_ls.healthy_indices.front()].work;
  const double hi_last = hi_ls.points[hi_ls.healthy_indices.back()].work;
  if (hi_first > lo_first + 1e-12 * std::max(1.0, lo_first) ||
      hi_last + 1e-12 * std::max(1.0, lo_last) < lo_last) {
    return false;
  }

  // 1. Exact value at every critical coordinate x_k inside [lo_first, lo_last].
  for (double x : crit) {
    if (x < lo_first - 1e-12 * std::max(1.0, lo_first) || x > lo_last + 1e-12 * std::max(1.0, lo_last)) continue;
    const auto lo_v = exact_or_bound_at(lo_ls, x);
    const auto hi_v = exact_or_bound_at(hi_ls, x);
    if (!lo_v.has_value() || !hi_v.has_value()) return false;
    if (!dominates_val(*lo_v, *hi_v)) return false;
  }

  // 2. Every interior open interval (x_k, x_{k+1}) inside [lo_first, lo_last].
  for (size_t k = 0; k + 1 < crit.size(); ++k) {
    const double a = crit[k];
    const double b = crit[k + 1];
    const double mid = 0.5 * (a + b);
    if (mid < lo_first || mid > lo_last) continue;
    const SeriesAffineSeg lo_seg = open_interval_segment(lo_ls, a, b);
    const SeriesAffineSeg hi_seg = open_interval_segment(hi_ls, a, b);
    if (!lo_seg.ok || !hi_seg.ok) return false;
    if (!dominates_val(lo_seg.eval(a), hi_seg.eval(a))) return false;
    if (!dominates_val(lo_seg.eval(b), hi_seg.eval(b))) return false;
  }
  return true;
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
  composite_sorted_.clear();
  kernel_bucket_index_.clear();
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
      scope_buckets_.push_back(ScopeBucket{ks, {}, {}, false, 0, {}, {}, {}, {}});
      bucket = &scope_buckets_.back();
    }
    if (ls.varies == MeasurementSeries::Varies::rows) {
      if (ls.context_independent) {
        bucket->ctx_independent_rows.push_back(i);
      } else if (ls.fixed_context_pos >= 0) {
        bucket->rows_by_ctx.emplace_back(ls.fixed_context_pos, i);
      }
    } else {
      if (ls.fixed_rows > 0) bucket->ctx_by_rows.emplace_back(ls.fixed_rows, i);
    }
  }
  for (auto& b : scope_buckets_) {
    std::sort(b.rows_by_ctx.begin(), b.rows_by_ctx.end());
    std::sort(b.ctx_by_rows.begin(), b.ctx_by_rows.end());
    b.healthy_ctx_intervals = build_monotone_intervals(b.rows_by_ctx, index_);
    b.healthy_row_intervals = build_monotone_intervals(b.ctx_by_rows, index_);
    for (size_t idx : b.ctx_independent_rows) {
      const auto& ls = index_[idx];
      if (ls.healthy_indices.size() >= 2) b.ctx_independent_healthy = true;
      for (size_t pi = 0; pi < ls.points.size(); ++pi) {
        if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
        b.ctx_independent_max_rows = std::max(b.ctx_independent_max_rows, ls.points[pi].rows);
      }
    }
    int grid_lo = -1, grid_hi = -1;
    for (const auto& [r_coord, idx] : b.ctx_by_rows) {
      const auto& ls = index_[idx];
      const bool ok_grid = ls.rows_interpolable && ls.healthy_indices.size() >= 2;
      if (ok_grid) {
        if (grid_lo < 0) grid_lo = r_coord;
        grid_hi = r_coord;
      } else if (grid_lo >= 0) {
        b.healthy_grid_row_intervals.emplace_back(grid_lo, grid_hi);
        grid_lo = grid_hi = -1;
      }
    }
    if (grid_lo >= 0) b.healthy_grid_row_intervals.emplace_back(grid_lo, grid_hi);
  }
  auto bucket_max_rows = [&](const ScopeBucket& bk) -> int {
    int mx = 0;
    for (const auto& e : bk.rows_by_ctx) {
      for (const auto& p : index_[e.second].points) mx = std::max(mx, p.rows);
    }
    for (size_t idx : bk.ctx_independent_rows) {
      for (const auto& p : index_[idx].points) mx = std::max(mx, p.rows);
    }
    for (const auto& e : bk.ctx_by_rows) {
      for (const auto& p : index_[e.second].points) mx = std::max(mx, p.rows);
    }
    return mx;
  };
  auto ends_with = [](const std::string& s, const char* suf, size_t n) {
    return s.size() > n && s.compare(s.size() - n, n, suf) == 0;
  };
  for (size_t i = 0; i < scope_buckets_.size(); ++i) {
    auto& b = scope_buckets_[i];
    for (size_t j = 0; j < scope_buckets_.size(); ++j) {
      if (i == j) continue;
      const auto& o = scope_buckets_[j];
      if (!(o.scope.dims == b.scope.dims) || o.scope.device != b.scope.device ||
          o.scope.precision != b.scope.precision) {
        continue;
      }
      if (b.scope.device == interfaces::WorkStage::Device::cpu && o.scope.cpu_threads != b.scope.cpu_threads) {
        continue;
      }
      if (ends_with(o.scope.kernel, "_l2", 3) &&
          o.scope.kernel.compare(0, o.scope.kernel.size() - 3, b.scope.kernel) == 0) {
        b.l2_bucket_idx = int(j);
        b.l2_max_rows = bucket_max_rows(o);
      } else if (ends_with(o.scope.kernel, "_l3", 3) &&
                 o.scope.kernel.compare(0, o.scope.kernel.size() - 3, b.scope.kernel) == 0) {
        b.l3_bucket_idx = int(j);
        b.l3_max_rows = bucket_max_rows(o);
      }
    }
  }
  for (size_t i = 0; i < scope_buckets_.size(); ++i) {
    const auto& sc = scope_buckets_[i].scope;
    kernel_bucket_index_[sc.kernel].push_back(i);
    composite_sorted_.push_back(CompositeBucketKey{hash_scope_fields(sc.kernel, sc.dims, sc.device, sc.precision), i});
  }
  std::sort(composite_sorted_.begin(), composite_sorted_.end(),
            [](const CompositeBucketKey& a, const CompositeBucketKey& b) {
              return a.hash != b.hash ? a.hash < b.hash : a.bucket_idx < b.bucket_idx;
            });
}

int32_t TimeSource::find_bucket_index_fields(std::string_view kernel, const interfaces::LayerDims& dims,
                                             interfaces::WorkStage::Device device, flyx_dtype precision,
                                             int cpu_threads, std::string_view extra_suffix) const noexcept {
  if (composite_sorted_.empty() || kernel.empty()) return -1;
  const uint64_t h = hash_scope_fields(kernel, dims, device, precision, extra_suffix);
  auto it = std::lower_bound(composite_sorted_.begin(), composite_sorted_.end(), h,
                             [](const CompositeBucketKey& e, uint64_t key) { return e.hash < key; });
  for (; it != composite_sorted_.end() && it->hash == h; ++it) {
    const auto& b = scope_buckets_[it->bucket_idx];
    if (b.scope.device != device || b.scope.precision != precision) continue;
    if (device == interfaces::WorkStage::Device::cpu && b.scope.cpu_threads != cpu_threads) continue;
    if (extra_suffix.empty()) {
      if (b.scope.kernel != kernel) continue;
    } else {
      if (b.scope.kernel.size() != kernel.size() + extra_suffix.size() ||
          b.scope.kernel.compare(0, kernel.size(), kernel) != 0 ||
          b.scope.kernel.compare(kernel.size(), extra_suffix.size(), extra_suffix) != 0) {
        continue;
      }
    }
    if (b.scope.dims == dims) return int32_t(it->bucket_idx);
  }
  return -1;
}

const TimeSource::ScopeBucket* TimeSource::find_bucket_fields(const std::string& kernel,
                                                              const interfaces::LayerDims& dims,
                                                              interfaces::WorkStage::Device device,
                                                              flyx_dtype precision, int cpu_threads) const {
  const int32_t idx = find_bucket_index_fields(kernel, dims, device, precision, cpu_threads);
  return idx >= 0 ? &scope_buckets_[size_t(idx)] : nullptr;
}

const TimeSource::ScopeBucket* TimeSource::find_bucket(const KernelScope& scope) const {
  return find_bucket_fields(scope.kernel, scope.dims, scope.device, scope.precision, scope.cpu_threads);
}

const TimeSource::ScopeBucket* TimeSource::pick_stage_bucket(const std::string& kernel,
                                                             const interfaces::LayerDims& dims,
                                                             interfaces::WorkStage::Device device,
                                                             flyx_dtype precision, int cpu_threads,
                                                             int rows_hi) const {
  const ScopeBucket* main_bucket = find_bucket_fields(kernel, dims, device, precision, cpu_threads);
  if (main_bucket) {
    const int cache_idx =
        (device == interfaces::WorkStage::Device::cpu) ? main_bucket->l3_bucket_idx : main_bucket->l2_bucket_idx;
    const int cache_max =
        (device == interfaces::WorkStage::Device::cpu) ? main_bucket->l3_max_rows : main_bucket->l2_max_rows;
    if (cache_idx >= 0 && size_t(cache_idx) < scope_buckets_.size() && rows_hi <= cache_max) {
      return &scope_buckets_[size_t(cache_idx)];
    }
    return main_bucket;
  }
  const std::string_view want_suf = (device == interfaces::WorkStage::Device::cpu) ? "_l3" : "_l2";
  const int32_t fb_idx = find_bucket_index_fields(kernel, dims, device, precision, cpu_threads, want_suf);
  return fb_idx >= 0 ? &scope_buckets_[size_t(fb_idx)] : nullptr;
}

const TimeSource::ScopeBucket* TimeSource::pick_stage_bucket(const KernelScope& scope, int rows_hi) const {
  return pick_stage_bucket(scope.kernel, scope.dims, scope.device, scope.precision, scope.cpu_threads, rows_hi);
}

int32_t TimeSource::resolve_stage_bucket_index(const interfaces::WorkStage& stage, int cpu_threads) const noexcept {
  if (stage.kernel.empty()) return -1;
  const int32_t main_idx =
      find_bucket_index_fields(stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads);
  if (main_idx >= 0) return main_idx;
  const std::string_view want_suf =
      (stage.device == interfaces::WorkStage::Device::cpu) ? std::string_view("_l3") : std::string_view("_l2");
  return find_bucket_index_fields(stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads, want_suf);
}

TimeSource::TimeSource(const SpeedTable& speed, BatchKind kind) : speed_(&speed), kind_(kind) {
  index_ = filter_series_for_kind(speed, kind);
  build_fast_index();
  // Residency indexes: one single-entry table per direction, so the scope can
  // never collide with a transfer series; Fix-2 validation and the two-rule
  // evaluator then run exactly as for kernel/transfer series.
  auto build_bytes_series = [kind](const std::vector<ResidencySeries::Point>& pts) -> LogicalMeasurementSeries {
    MeasurementSeries entry;
    entry.varies = MeasurementSeries::Varies::bytes;
    entry.batch = kind;
    entry.device = interfaces::WorkStage::Device::host_ram_stage;
    entry.host_memory_class = HostMemoryClass::pinned;
    for (const auto& p : pts) {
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
    return idx.empty() ? LogicalMeasurementSeries{} : std::move(idx.front());
  };
  for (const auto& series : speed.residency_series) {
    residency_index_.emplace_back(series.direction, build_bytes_series(series.points));
  }
  if (!speed.row_buffer_alloc_points.empty()) {
    row_buffer_alloc_index_ = build_bytes_series(speed.row_buffer_alloc_points);
  }
  if (!speed.row_buffer_free_points.empty()) {
    row_buffer_free_index_ = build_bytes_series(speed.row_buffer_free_points);
  }
  auto serving_rows = [&](const auto& serving, const auto& independent) {
    auto points = serving;
    // Keep the wide pre-open points as brackets where the serving load cannot
    // measure the entire ladder. Smaller pre-open points use a different
    // allocation regime and can contradict the serving measurements.
    const auto widest = std::max_element(serving.begin(), serving.end(),
                                         [](const auto& a, const auto& b) { return a.bytes < b.bytes; });
    for (const auto& p : independent) {
      if (p.bytes > widest->bytes) points.push_back(p);
    }
    return build_bytes_series(points);
  };
  if (!speed.serving_row_buffer_alloc_points.empty()) {
    serving_row_buffer_alloc_index_ = serving_rows(speed.serving_row_buffer_alloc_points,
                                                  speed.row_buffer_alloc_points);
  }
  if (!speed.serving_row_buffer_free_points.empty()) {
    serving_row_buffer_free_index_ = serving_rows(speed.serving_row_buffer_free_points,
                                                 speed.row_buffer_free_points);
  }
}

StageBound TimeSource::stage_ms(const interfaces::WorkStage& stage, double axis, int cpu_threads, int query_rows,
                                int query_ctx_lo, int query_ctx_hi, bool collect_basis,
                                std::vector<MeasuredTimeDiff>* diffs_out, const std::string* scope_name,
                                const std::string* cid, std::optional<int> pass_pos) const {
  if (stage.measurement_rows > 0) query_rows = stage.measurement_rows;
  if (!(axis > 0) || !std::isfinite(axis) || query_rows <= 0 || stage.kernel.empty()) {
    return stage_ms_from_bucket(nullptr, stage, axis, cpu_threads, query_rows, query_ctx_lo, query_ctx_hi,
                                collect_basis, diffs_out, scope_name, cid, pass_pos);
  }
  const ScopeBucket* bucket =
      pick_stage_bucket(stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads, query_rows);
  return stage_ms_from_bucket(bucket, stage, axis, cpu_threads, query_rows, query_ctx_lo, query_ctx_hi,
                              collect_basis, diffs_out, scope_name, cid, pass_pos);
}

StageBound TimeSource::stage_ms_by_bucket_index(
    int32_t bucket_index, const interfaces::WorkStage& stage, double axis, int cpu_threads, int query_rows,
    int query_ctx_lo, int query_ctx_hi, bool collect_basis, std::vector<MeasuredTimeDiff>* diffs_out,
    const std::string* scope_name, const std::string* cid, std::optional<int> pass_pos) const {
  if (stage.measurement_rows > 0) query_rows = stage.measurement_rows;
  const ScopeBucket* bucket = nullptr;
  if (query_rows > 0 && bucket_index >= 0 && size_t(bucket_index) < scope_buckets_.size()) {
    bucket = &scope_buckets_[size_t(bucket_index)];
    const int cache_idx =
        (stage.device == interfaces::WorkStage::Device::cpu) ? bucket->l3_bucket_idx : bucket->l2_bucket_idx;
    const int cache_max =
        (stage.device == interfaces::WorkStage::Device::cpu) ? bucket->l3_max_rows : bucket->l2_max_rows;
    if (cache_idx >= 0 && size_t(cache_idx) < scope_buckets_.size() && query_rows <= cache_max) {
      bucket = &scope_buckets_[size_t(cache_idx)];
    }
  }
  return stage_ms_from_bucket(bucket, stage, axis, cpu_threads, query_rows, query_ctx_lo, query_ctx_hi,
                              collect_basis, diffs_out, scope_name, cid, pass_pos);
}

StageBound TimeSource::stage_ms_from_bucket(const ScopeBucket* bucket, const interfaces::WorkStage& stage, double axis,
                                            int cpu_threads, int query_rows, int query_ctx_lo, int query_ctx_hi,
                                            bool collect_basis, std::vector<MeasuredTimeDiff>* diffs_out,
                                            const std::string* scope_name, const std::string* cid,
                                            std::optional<int> pass_pos) const {
  StageBound out;
  if (!(axis > 0) || !std::isfinite(axis)) {
    const KernelScope ks{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
    out.missing = "unmeasured scope: non-positive or non-finite work axis (" + scope_text(ks, axis) + ")";
    return out;
  }
  if (stage.kernel.empty() || !bucket) {
    const KernelScope ks{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
    out.missing = "unmeasured scope: stage " + scope_text(ks, axis);
    return out;
  }

  WorkBoundResult exact_res;
  WorkBoundResult bound_res;
  auto check_series = [&](const LogicalMeasurementSeries& ls, bool ignore_ctx_for_rows) {
    if (diffs_out && scope_name && cid) {
      for (const auto& c : ls.contradictions) {
        emit_work_contradiction(diffs_out, *scope_name, *cid, pass_pos, stage.stage_id, c.lo, c.hi, c.ratio);
      }
    }
    for (size_t pi = 0; pi < ls.points.size(); ++pi) {
      const auto& p = ls.points[pi];
      if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
      const bool shape_exact = (ls.varies == MeasurementSeries::Varies::rows)
                                   ? (p.rows == query_rows && (ignore_ctx_for_rows || p.context_pos == query_ctx_lo))
                                   : (p.rows == query_rows && p.context_pos == query_ctx_lo &&
                                      (p.context_length <= 0 || p.context_length == query_ctx_lo ||
                                       p.context_length == query_ctx_hi));
      if (shape_exact && work_near(p.work, axis) && p.max_ms > 0) {
        if (!exact_res.found || p.max_ms > exact_res.ms) {
          exact_res.has_series = true;
          exact_res.found = true;
          exact_res.is_bound = false;
          exact_res.ms = p.max_ms;
          exact_res.noise_ms = std::max(0.0, p.max_ms - p.min_ms);
          exact_res.work = p.work;
          exact_res.sample_count = p.sample_count;
          exact_res.min_ms = p.min_ms;
          exact_res.max_ms = p.max_ms;
          exact_res.seg_w_lo = p.work;
          exact_res.seg_w_hi = p.work;
          exact_res.seg_tag = 1;
        }
      }
    }
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, axis, collect_basis);
    if (b.ok && b.bound_ms > 0) {
      if (!bound_res.found || b.bound_ms < bound_res.ms) {
        bound_res.has_series = true;
        bound_res.found = true;
        bound_res.is_bound = true;
        bound_res.ms = b.bound_ms;
        bound_res.noise_ms = b.noise_ms;
        bound_res.work = axis;
        bound_res.linear_interp_ms = b.linear_interp_ms;
        if (collect_basis) bound_res.bound_from_samples = b.basis;
        bound_res.sample_count = b.sample_count;
        bound_res.min_ms = b.min_ms;
        bound_res.max_ms = b.max_ms;
        bound_res.seg_w_lo = b.seg_w_lo;
        bound_res.seg_w_hi = b.seg_w_hi;
        bound_res.seg_tag = b.seg_tag != 0 ? b.seg_tag : 2;
      }
    }
  };

  // Context-independent Varies::rows series serve every context_pos >= 0.
  for (size_t idx : bucket->ctx_independent_rows) {
    check_series(index_[idx], true);
  }
  // O(log N) binary search in rows_by_ctx for query_ctx_lo.
  {
    auto it = std::lower_bound(
        bucket->rows_by_ctx.begin(), bucket->rows_by_ctx.end(), query_ctx_lo,
        [](const std::pair<int, size_t>& entry, int val) { return entry.first < val; });
    for (; it != bucket->rows_by_ctx.end() && it->first == query_ctx_lo; ++it) {
      check_series(index_[it->second], false);
    }
  }
  // O(log N) binary search in ctx_by_rows for query_rows, with two-rule
  // bracketing between adjacent rows_interpolable grid series where exact is absent.
  {
    auto it = std::lower_bound(
        bucket->ctx_by_rows.begin(), bucket->ctx_by_rows.end(), query_rows,
        [](const std::pair<int, size_t>& entry, int val) { return entry.first < val; });
    bool exact_row_hit = false;
    for (auto hit = it; hit != bucket->ctx_by_rows.end() && hit->first == query_rows; ++hit) {
      check_series(index_[hit->second], false);
      exact_row_hit = true;
    }
    if (!exact_row_hit && query_rows > 0 && it != bucket->ctx_by_rows.begin() && it != bucket->ctx_by_rows.end()) {
      const LogicalMeasurementSeries* lo_ls = nullptr;
      int lo_r = 0;
      for (auto back = it; back != bucket->ctx_by_rows.begin();) {
        --back;
        const auto& cand = index_[back->second];
        if (cand.rows_interpolable && !cand.healthy_indices.empty()) {
          lo_ls = &cand;
          lo_r = back->first;
          break;
        }
      }
      const LogicalMeasurementSeries* hi_ls = nullptr;
      int hi_r = 0;
      for (auto fwd = it; fwd != bucket->ctx_by_rows.end(); ++fwd) {
        const auto& cand = index_[fwd->second];
        if (cand.rows_interpolable && !cand.healthy_indices.empty()) {
          hi_ls = &cand;
          hi_r = fwd->first;
          break;
        }
      }
      if (lo_ls && hi_ls && lo_r < query_rows && query_rows < hi_r) {
        if (diffs_out && scope_name && cid) {
          for (const auto& c : lo_ls->contradictions) {
            emit_work_contradiction(diffs_out, *scope_name, *cid, pass_pos, stage.stage_id, c.lo, c.hi, c.ratio);
          }
          for (const auto& c : hi_ls->contradictions) {
            emit_work_contradiction(diffs_out, *scope_name, *cid, pass_pos, stage.stage_id, c.lo, c.hi, c.ratio);
          }
        }
        // Section 5 Build Step 5: named cross-width bound at fixed p inside one
        // dispatch/cache/tiling regime:
        //   U(u, p) = min(U(b, p), U(a, p) * work(u, p) / work(a, p)) for a <= u <= b.
        // Compute exact causal/window/QSA work at fixed p = query_ctx_lo for lo_r and hi_r.
        auto fixed_p_attn_work = [&](int r_val) -> double {
          if (stage.dims.recurrent || stage.dims.n_heads <= 0 || stage.dims.head_dim <= 0) {
            return axis * (double(r_val) / double(query_rows));
          }
          const int64_t p0 = std::max(0, query_ctx_lo);
          const int64_t sw = stage.dims.sliding_window;
          const int64_t qsa_cap =
              (stage.dims.qsa_sink > 0 || stage.dims.qsa_keep > 0)
                  ? int64_t(stage.dims.qsa_sink) + int64_t(stage.dims.qsa_keep) * std::max<int64_t>(0, stage.dims.qsa_group)
                  : 0;
          int64_t cap = sw;
          if (qsa_cap > 0) cap = (cap > 0) ? std::min(cap, qsa_cap) : qsa_cap;
          const int64_t A = p0 + 1;
          const int64_t B = p0 + int64_t(r_val);
          double pairs = 0.0;
          if (cap <= 0 || B <= cap) {
            pairs = 0.5 * double(B - A + 1) * double(A + B);
          } else if (A >= cap) {
            pairs = double(r_val) * double(cap);
          } else {
            const int64_t n1 = cap - A;
            pairs = 0.5 * double(n1) * double(A + cap - 1) + double(B - cap + 1) * double(cap);
          }
          const double w_exact = 4.0 * pairs * double(stage.dims.n_heads) * double(stage.dims.head_dim);
          return (w_exact > 0.0) ? w_exact : (axis * (double(r_val) / double(query_rows)));
        };
        const double w_lo = fixed_p_attn_work(lo_r);
        const double w_hi = fixed_p_attn_work(hi_r);
        const TwoRuleSeriesBound b_lo = evaluate_two_rule_series_bound(*lo_ls, w_lo, collect_basis);
        const TwoRuleSeriesBound b_hi = evaluate_two_rule_series_bound(*hi_ls, w_hi, collect_basis);
        if (b_lo.ok && b_hi.ok && w_lo > 0.0 && w_hi > 0.0) {
          const double r_scale = axis / w_lo;
          const double rule_a = b_hi.bound_ms;
          const double rule_b = b_lo.bound_ms * r_scale;
          const bool use_b = (rule_b <= rule_a);
          const double win_ms = use_b ? rule_b : rule_a;
          if (win_ms > 0 && (!bound_res.found || win_ms < bound_res.ms)) {
            bound_res.has_series = true;
            bound_res.found = true;
            bound_res.is_bound = true;
            bound_res.ms = win_ms;
            bound_res.noise_ms = use_b ? (b_lo.noise_ms * r_scale) : b_hi.noise_ms;
            bound_res.work = axis;
            const double t_lo = b_lo.bound_ms;
            const double t_hi = b_hi.bound_ms;
            const double frac = double(query_rows - lo_r) / double(hi_r - lo_r);
            bound_res.linear_interp_ms = t_lo + (t_hi - t_lo) * frac;
            if (collect_basis) {
              bound_res.bound_from_samples =
                  (use_b ? "cross_width rule(b) ray from r=" : "cross_width rule(a) cap from r=") +
                  std::to_string(use_b ? lo_r : hi_r);
            }
            bound_res.sample_count = std::min(b_lo.sample_count, b_hi.sample_count);
            bound_res.min_ms = std::min(b_lo.min_ms * r_scale, b_hi.min_ms);
            bound_res.max_ms = win_ms;
            bound_res.seg_w_lo = axis;
            bound_res.seg_w_hi = axis;
            bound_res.seg_tag = use_b ? 4 : 5;
          }
        }
      }
    }
  }

  const WorkBoundResult* win = exact_res.found ? &exact_res : (bound_res.found ? &bound_res : nullptr);
  if (!win) {
    const KernelScope ks{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
    out.missing = "unmeasured scope: stage " + scope_text(ks, axis);
    return out;
  }
  out.ok = true;
  out.ms = win->ms;
  out.noise_ms = win->noise_ms;
  out.min_ms = win->min_ms;
  out.linear_interp_ms = win->linear_interp_ms;
  out.is_bound = win->is_bound;
  out.sample_count = win->sample_count;
  out.seg_w_lo = win->seg_w_lo;
  out.seg_w_hi = win->seg_w_hi;
  out.seg_tag = win->seg_tag;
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
    if (!ls.contradictions.empty()) out.contradicted = true;
    if (diffs_out && scope_name && cid && stage_id) {
      for (const auto& c : ls.contradictions) {
        emit_work_contradiction(diffs_out, *scope_name, *cid, pass_pos, *stage_id, c.lo, c.hi, c.ratio);
      }
    }
    double exact_ms = -1.0;
    double exact_noise = 0.0;
    int exact_count = 0;
    for (size_t pi = 0; pi < ls.points.size(); ++pi) {
      const auto& p = ls.points[pi];
      if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
      if (work_near(p.bytes, bytes) && p.max_ms > exact_ms) {
        exact_ms = p.max_ms;
        exact_noise = std::max(0.0, p.max_ms - p.min_ms);
        exact_count = p.sample_count;
      }
    }
    if (exact_ms >= 0.0) {
      if (!check_physical(exact_ms, exact_count)) return out;
      out.ok = true;
      out.is_bound = false;
      out.ms = exact_ms;
      out.noise_ms = exact_noise;
      out.sample_count = exact_count;
      out.seg_tag = 1;
      out.min_ms = exact_ms - exact_noise;
      out.max_ms = exact_ms;
      out.seg_w_lo = bytes;
      out.seg_w_hi = bytes;
      return out;
    }
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes, collect_basis);
    if (b.ok) {
      if (!check_physical(b.bound_ms, b.sample_count)) return out;
      out.ok = true;
      out.is_bound = true;
      out.ms = b.bound_ms;
      out.noise_ms = b.noise_ms;
      out.sample_count = b.sample_count;
      out.linear_interp_ms = b.linear_interp_ms;
      out.seg_w_lo = b.seg_w_lo;
      out.seg_w_hi = b.seg_w_hi;
      out.seg_tag = b.seg_tag;
      out.min_ms = b.min_ms;
      out.max_ms = b.max_ms;
      out.rule_b_dropped = b.rule_b_dropped;
      out.bracket_lo_work = b.bracket_lo_work;
      out.bracket_lo_ms = b.bracket_lo_ms;
      out.bracket_hi_work = b.bracket_hi_work;
      out.bracket_hi_ms = b.bracket_hi_ms;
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
    char range[200];
    if (ls->points.empty())
      std::snprintf(range, sizeof range, "no measured point");
    else
      std::snprintf(range, sizeof range, "measured %.0f..%.0f bytes in %zu points", ls->points.front().work,
                    ls->points.back().work, ls->points.size());
    char asked[48];
    std::snprintf(asked, sizeof asked, "%.0f", bytes);
    out.missing = std::string("unmeasured scope: residency_change_ms ") + name +
                  " series has no boundable point for these bytes (need sample_count >= 2): " +
                  std::string(asked) + " bytes asked, " + range;
    return out;
  }
  out.ok = true;
  out.ms = b.bound_ms;
  out.noise_ms = b.noise_ms;
  out.sample_count = b.sample_count;
  out.seg_w_lo = b.seg_w_lo;
  out.seg_w_hi = b.seg_w_hi;
  out.seg_tag = b.seg_tag;
  out.min_ms = b.min_ms;
  out.max_ms = b.max_ms;
  out.rule_b_dropped = b.rule_b_dropped;
  out.bracket_lo_work = b.bracket_lo_work;
  out.bracket_lo_ms = b.bracket_lo_ms;
  out.bracket_hi_work = b.bracket_hi_work;
  out.bracket_hi_ms = b.bracket_hi_ms;
  if (collect_basis) out.basis = b.basis;
  return out;
}

TransferBound TimeSource::row_buffer_alloc_ms(double bytes, bool collect_basis, bool serving) const {
  TransferBound out;
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (bytes == 0) {
      out.ok = true;
      out.ms = 0;
      return out;
    }
    out.missing = "unmeasured scope: non-positive or non-finite row_buffer_alloc bytes";
    return out;
  }
  const auto& index = serving && serving_row_buffer_alloc_index_ ? serving_row_buffer_alloc_index_
                                                               : row_buffer_alloc_index_;
  if (!index) {
    out.missing = "unmeasured scope: row_buffer_alloc_ms has no measured series";
    return out;
  }
  const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(*index, bytes, collect_basis);
  if (!b.ok) {
    out.missing =
        "unmeasured scope: row_buffer_alloc_ms series has no boundable point for these bytes (need sample_count >= 2)";
    return out;
  }
  out.ok = true;
  out.ms = b.bound_ms;
  out.noise_ms = b.noise_ms;
  out.sample_count = b.sample_count;
  out.seg_w_lo = b.seg_w_lo;
  out.seg_w_hi = b.seg_w_hi;
  out.seg_tag = b.seg_tag;
  out.min_ms = b.min_ms;
  out.max_ms = b.max_ms;
  out.rule_b_dropped = b.rule_b_dropped;
  out.bracket_lo_work = b.bracket_lo_work;
  out.bracket_lo_ms = b.bracket_lo_ms;
  out.bracket_hi_work = b.bracket_hi_work;
  out.bracket_hi_ms = b.bracket_hi_ms;
  if (collect_basis) out.basis = b.basis;
  return out;
}

TransferBound TimeSource::row_buffer_free_ms(double bytes, bool collect_basis, bool serving) const {
  TransferBound out;
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (bytes == 0) {
      out.ok = true;
      out.ms = 0;
      return out;
    }
    out.missing = "unmeasured scope: non-positive or non-finite row_buffer_free bytes";
    return out;
  }
  const auto& index = serving && serving_row_buffer_free_index_ ? serving_row_buffer_free_index_
                                                              : row_buffer_free_index_;
  if (!index) {
    out.missing = "unmeasured scope: row_buffer_free_ms has no measured series";
    return out;
  }
  const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(*index, bytes, collect_basis);
  if (!b.ok) {
    out.missing =
        "unmeasured scope: row_buffer_free_ms series has no boundable point for these bytes (need sample_count >= 2)";
    return out;
  }
  out.ok = true;
  out.ms = b.bound_ms;
  out.noise_ms = b.noise_ms;
  out.sample_count = b.sample_count;
  out.seg_w_lo = b.seg_w_lo;
  out.seg_w_hi = b.seg_w_hi;
  out.seg_tag = b.seg_tag;
  out.min_ms = b.min_ms;
  out.max_ms = b.max_ms;
  out.rule_b_dropped = b.rule_b_dropped;
  out.bracket_lo_work = b.bracket_lo_work;
  out.bracket_lo_ms = b.bracket_lo_ms;
  out.bracket_hi_work = b.bracket_hi_work;
  out.bracket_hi_ms = b.bracket_hi_ms;
  if (collect_basis) out.basis = b.basis;
  return out;
}

std::string transfer_sample_text(const TransferBound& bound, double bytes) {
  if (!bound.ok) return "none";
  auto provider = [&] {
    return "(min_ms=" + fmt_scope_num(bound.min_ms) + ", max_ms=" + fmt_scope_num(bound.max_ms) +
           ", n=" + std::to_string(bound.sample_count) + ")";
  };
  if (bound.seg_tag == 1) {
    return "exact point bytes=" + std::to_string(uint64_t(bytes)) + " max_ms=" + fmt_scope_num(bound.ms) + " " + provider();
  }
  if (bound.seg_tag == 0) {
    // Fixed cost (graph capture) or a zero-byte move: nothing bracketed.
    return bound.basis.empty() ? provider() : bound.basis + " " + provider();
  }
  const bool rule_b = bound.seg_tag == 2;
  std::string text = rule_b ? "rule(b)" : "rule(a)";
  if (bound.bracket_hi_work > 0) {
    text += " over [bytes=" + std::to_string(uint64_t(bound.bracket_lo_work)) + " (" +
            fmt_scope_num(bound.bracket_lo_ms) + " ms), bytes=" + std::to_string(uint64_t(bound.bracket_hi_work)) +
            " (" + fmt_scope_num(bound.bracket_hi_ms) + " ms)]";
  } else if (!bound.basis.empty()) {
    text = bound.basis;
  }
  text += rule_b ? " ray from lo " : " cap from hi ";
  text += "= " + fmt_scope_num(bound.ms) + " ms at bytes=" + std::to_string(uint64_t(bytes)) + " " + provider();
  if (bound.rule_b_dropped) text += " [rule(b) dropped]";
  return text;
}

TransferBound TimeSource::graph_capture_ms(bool collect_basis) const {
  TransferBound out;
  if (!speed_ || !is_measured_fixed_cost(speed_->graph_capture_ms)) {
    out.missing = "unmeasured scope: fixed cost graph_capture_ms";
    return out;
  }
  out.ok = true;
  out.ms = speed_->graph_capture_ms.value;
  out.noise_ms = std::max(0.0, speed_->graph_capture_ms.spread_ms);
  out.sample_count = speed_->graph_capture_ms.sample_count;
  out.max_ms = out.ms;
  out.min_ms = std::max(0.0, out.ms - out.noise_ms);
  if (collect_basis) out.basis = "measured fixed cost";
  return out;
}

bool TimeSource::has_continuous_stage_coverage(const KernelScope& scope, int ctx_lo, int ctx_hi, int rows_lo,
                                               int rows_hi) const {
  const ScopeBucket* main_b = find_bucket(scope);
  if (main_b) {
    const int cache_idx =
        (scope.device == interfaces::WorkStage::Device::cpu) ? main_b->l3_bucket_idx : main_b->l2_bucket_idx;
    const int cache_max =
        (scope.device == interfaces::WorkStage::Device::cpu) ? main_b->l3_max_rows : main_b->l2_max_rows;
    if (cache_idx >= 0 && rows_lo <= cache_max && rows_hi > cache_max) {
      return false;  // crosses L2/L3 cache branch point
    }
  }
  const ScopeBucket* b = pick_stage_bucket(scope, rows_hi);
  if (!b) return false;
  if (range_covered(b->healthy_ctx_intervals, ctx_lo, ctx_hi)) return true;
  if (range_covered(b->healthy_row_intervals, rows_lo, rows_hi)) return true;
  if (b->ctx_independent_healthy && rows_lo >= 1 && rows_hi <= b->ctx_independent_max_rows) return true;
  if (range_covered(b->healthy_grid_row_intervals, rows_lo, rows_hi)) return true;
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

void TimeSource::append_scope_breakpoints(const KernelScope& scope, std::vector<int>& out_rows,
                                          std::vector<int64_t>& out_ctxs) const {
  auto emit_bucket = [&](const ScopeBucket& b) {
    // Only add branch/discontinuity boundaries, NOT every smooth ladder point inside a
    // monotone two-rule series (two-rule bounds are already monotone across interior points!).
    // Specifically:
    // - L2/L3 cache split boundary (cache_max + 1)
    // - healthy_ctx_intervals / healthy_row_intervals endpoints (for discrete non-monotone series)
    // - endpoints of rows_by_ctx / ctx_by_rows when not covered by ctx_independent / rows_interpolable
    for (const auto& [lo, hi] : b.healthy_ctx_intervals) {
      out_ctxs.push_back(lo);
      out_ctxs.push_back(int64_t(hi) + 1);
    }
    for (const auto& [lo, hi] : b.healthy_row_intervals) {
      out_rows.push_back(lo);
      out_rows.push_back(hi + 1);
    }
    for (const auto& [lo, hi] : b.healthy_grid_row_intervals) {
      out_rows.push_back(lo);
      out_rows.push_back(hi + 1);
    }
    for (size_t idx : b.ctx_independent_rows) {
      const auto& ls = index_[idx];
      if (ls.healthy_indices.empty()) continue;
      // Add endpoints of the measured range (first and last + 1).
      const int r_first = ls.points[ls.healthy_indices.front()].rows;
      const int r_last = ls.points[ls.healthy_indices.back()].rows;
      if (r_first > 1) out_rows.push_back(r_first);
      if (r_last > 0) out_rows.push_back(r_last + 1);
    }
  };
  const ScopeBucket* main_b = find_bucket(scope);
  if (main_b) {
    emit_bucket(*main_b);
    const int cache_idx =
        (scope.device == interfaces::WorkStage::Device::cpu) ? main_b->l3_bucket_idx : main_b->l2_bucket_idx;
    const int cache_max =
        (scope.device == interfaces::WorkStage::Device::cpu) ? main_b->l3_max_rows : main_b->l2_max_rows;
    if (cache_idx >= 0 && size_t(cache_idx) < scope_buckets_.size()) {
      if (cache_max > 0) out_rows.push_back(cache_max + 1);
      emit_bucket(scope_buckets_[size_t(cache_idx)]);
    }
  } else {
    const ScopeBucket* fallback = pick_stage_bucket(scope, 1);
    if (fallback) emit_bucket(*fallback);
  }
}

}  // namespace flyx::plan
