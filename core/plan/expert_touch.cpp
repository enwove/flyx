// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 expert touch source (2D offload): definitions. See expert_touch.h.
#include "core/plan/expert_touch.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace flyx::plan {

const char* ExpertTouchSource::implementation_name() {
  return "physical_bound_tightened_by_measured_series";
}

void ExpertTouchSource::set_layer(int layer, int n_experts, int top_k) {
  for (auto& l : layers_) {
    if (l.layer == layer) {
      l.n_experts = n_experts;
      l.top_k = top_k;
      return;
    }
  }
  layers_.push_back(LayerShape{layer, n_experts, top_k});
}

void ExpertTouchSource::finalize_series(Series& s) {
  std::sort(s.points.begin(), s.points.end(),
            [](const ExpertTouchPoint& a, const ExpertTouchPoint& b) { return a.rows < b.rows; });
  s.d_healthy.clear();
  s.t_healthy.clear();
  s.d_b_dropped.clear();
  s.t_b_dropped.clear();

  std::vector<size_t> elig;
  elig.reserve(s.points.size());
  for (size_t i = 0; i < s.points.size(); ++i) {
    const auto& p = s.points[i];
    if (p.sample_count >= 2 && p.rows > 0 && p.distinct >= 0 && p.touched_rows >= 0) {
      elig.push_back(i);
    }
  }
  auto build_healthy = [&](auto getter, std::vector<size_t>& healthy_out,
                           std::vector<std::pair<size_t, size_t>>& b_dropped_out) {
    std::vector<char> excluded(elig.size(), 0);
    for (size_t i = 0; i + 1 < elig.size(); ++i) {
      const auto& lo = s.points[elig[i]];
      const auto& hi = s.points[elig[i + 1]];
      if (hi.rows <= lo.rows) continue;
      const double vlo = getter(lo);
      const double vhi = getter(hi);
      // Rule (a): mean touched never falls as rows grow. Contradictory pair
      // excludes BOTH points from interpolation (Fix-2 healthy-point rule).
      if (vhi < vlo - 1e-12) {
        excluded[i] = 1;
        excluded[i + 1] = 1;
      }
      // Rule (b): mean touched per row never rises as rows grow. Contradictory
      // pair drops only that interval's rule-(b) ray.
      const double rlo = vlo / double(lo.rows);
      const double rhi = vhi / double(hi.rows);
      if (rhi > rlo * (1.0 + 1e-12) + 1e-12) {
        b_dropped_out.emplace_back(elig[i], elig[i + 1]);
      }
    }
    for (size_t i = 0; i < elig.size(); ++i) {
      if (!excluded[i]) healthy_out.push_back(elig[i]);
    }
  };
  build_healthy([](const ExpertTouchPoint& p) { return p.distinct; }, s.d_healthy, s.d_b_dropped);
  build_healthy([](const ExpertTouchPoint& p) { return p.touched_rows; }, s.t_healthy, s.t_b_dropped);
}

void ExpertTouchSource::record(int layer, int resident_experts, const ExpertTouchPoint& point) {
  if (point.rows <= 0 || !(point.distinct >= 0) || !(point.touched_rows >= 0) || point.sample_count < 1) return;
  auto merge_into = [&](Series& s) {
    for (auto& existing : s.points) {
      if (existing.rows == point.rows) {
        const double n0 = double(existing.sample_count);
        const double n1 = double(point.sample_count);
        existing.distinct = (existing.distinct * n0 + point.distinct * n1) / (n0 + n1);
        existing.touched_rows = (existing.touched_rows * n0 + point.touched_rows * n1) / (n0 + n1);
        existing.sample_count += point.sample_count;
        finalize_series(s);
        return;
      }
    }
    s.points.push_back(point);
    finalize_series(s);
  };
  for (auto& s : series_) {
    if (s.layer == layer && s.resident_experts == resident_experts) {
      merge_into(s);
      return;
    }
  }
  Series s;
  s.layer = layer;
  s.resident_experts = resident_experts;
  s.points.push_back(point);
  finalize_series(s);
  series_.push_back(std::move(s));
}

ExpertTouch ExpertTouchSource::physical_bound(int layer, int resident_experts, int rows) const {
  if (rows <= 0) return ExpertTouch{0, 0.0, ExpertTouchKind::physical_bound};
  const LayerShape* shape = nullptr;
  for (const auto& l : layers_) {
    if (l.layer == layer) {
      shape = &l;
      break;
    }
  }
  if (!shape || shape->n_experts <= 0 || shape->top_k <= 0)
    return ExpertTouch{-1, -1.0, ExpertTouchKind::unknown};
  const int non_resident = std::max(0, shape->n_experts - resident_experts);
  const int64_t pairs = int64_t(rows) * int64_t(shape->top_k);
  const int distinct = int(std::min<int64_t>(int64_t(non_resident), pairs));
  const double touched = std::min(double(pairs), double(distinct) * double(rows));
  return ExpertTouch{distinct, touched, ExpertTouchKind::physical_bound};
}

namespace {

bool interp_two_rule(const std::vector<ExpertTouchPoint>& pts, const std::vector<size_t>& healthy,
                     const std::vector<std::pair<size_t, size_t>>& b_dropped, int rows,
                     double (*getter)(const ExpertTouchPoint&), double* out_val) {
  if (healthy.empty()) return false;
  const auto& first = pts[healthy.front()];
  const auto& last = pts[healthy.back()];
  if (rows < first.rows) {
    // Rule (a): mean never falls as rows grow -> capped by first healthy point.
    *out_val = getter(first);
    return true;
  }
  if (rows > last.rows) {
    // Rule (b): mean per row never rises as rows grow -> linear ray from last healthy point.
    *out_val = getter(last) * (double(rows) / double(last.rows));
    return true;
  }
  for (size_t k = 0; k + 1 < healthy.size(); ++k) {
    const size_t loi = healthy[k];
    const size_t hii = healthy[k + 1];
    if (pts[loi].rows == rows) {
      *out_val = getter(pts[loi]);
      return true;
    }
    if (pts[hii].rows == rows) {
      *out_val = getter(pts[hii]);
      return true;
    }
    if (pts[loi].rows < rows && rows < pts[hii].rows) {
      const double bound_a = getter(pts[hii]);
      bool dropped = false;
      for (const auto& [a, b] : b_dropped) {
        if (a == loi && b == hii) {
          dropped = true;
          break;
        }
      }
      const double bound_b = dropped ? bound_a : getter(pts[loi]) * (double(rows) / double(pts[loi].rows));
      *out_val = std::min(bound_a, bound_b);
      return true;
    }
  }
  if (pts[healthy.front()].rows == rows) {
    *out_val = getter(pts[healthy.front()]);
    return true;
  }
  return false;
}

}  // namespace

ExpertTouch ExpertTouchSource::expert_touch(int layer, int resident_experts, int rows) const {
  const ExpertTouch phys = physical_bound(layer, resident_experts, rows);
  if (phys.distinct < 0 || rows <= 0) return phys;

  // F2 addition: per-expert frequencies price every candidate resident count
  // from the same samples (exact by linearity, no independence assumption).
  // Preferred over the exact-point mean (which only prices the loaded S).
  ExpertTouch from_qh;
  if (expert_touch_from_per_expert(layer, resident_experts, rows, &from_qh)) {
    return from_qh;
  }

  const Series* series = nullptr;
  for (const auto& s : series_) {
    if (s.layer == layer && s.resident_experts == resident_experts) {
      series = &s;
      break;
    }
  }
  if (!series) return phys;

  // Exact eligible measured width: return ITS OWN measured mean (clipped only
  // by physical_bound), NEVER overwritten by another width's mean.
  // Hard invariants (F2 addition, checked in CPU test + every trace record):
  // D<=T<=r*top_k, D<=experts outside S, D==T at r==1.
  for (const auto& p : series->points) {
    if (p.rows == rows && p.sample_count >= 2 && p.distinct >= 0 && p.touched_rows >= 0) {
      int distinct = std::clamp(int(std::ceil(p.distinct - 1e-12)), 0, phys.distinct);
      double touched = std::clamp(p.touched_rows, 0.0, phys.touched_rows);
      touched = std::min(touched, double(distinct) * double(rows));
      // Enforce D<=T (each distinct carries >=1 row); at r==1 each distinct
      // carries exactly one row, so T==D (fixes trace D=2 vs T=1.125).
      if (rows == 1) {
        touched = double(distinct);
      } else {
        touched = std::max(touched, double(distinct));
      }
      return ExpertTouch{distinct, touched, ExpertTouchKind::measured_mean};
    }
  }

  // Between healthy measured widths: apply Fix-2 two-rule interpolation,
  // clipped by physical_bound. Where unmeasured (or no healthy points), fall
  // back to physical_bound.
  double mean_distinct = double(phys.distinct);
  double mean_touched = phys.touched_rows;
  const bool used_d =
      interp_two_rule(series->points, series->d_healthy, series->d_b_dropped, rows,
                      [](const ExpertTouchPoint& p) { return p.distinct; }, &mean_distinct);
  const bool used_t =
      interp_two_rule(series->points, series->t_healthy, series->t_b_dropped, rows,
                      [](const ExpertTouchPoint& p) { return p.touched_rows; }, &mean_touched);
  if (!used_d && !used_t) return phys;

  const int distinct = std::clamp(int(std::ceil(mean_distinct - 1e-12)), 0, phys.distinct);
  double touched = std::clamp(mean_touched, 0.0, phys.touched_rows);
  touched = std::min(touched, double(distinct) * double(rows));
  if (rows == 1) touched = double(distinct);
  else touched = std::max(touched, double(distinct));
  return ExpertTouch{distinct, touched, ExpertTouchKind::measured_mean};
}

std::vector<int> ExpertTouchSource::measured_row_widths() const {
  std::vector<int> out;
  for (const auto& s : series_) {
    for (const auto& p : s.points) {
      if (p.sample_count >= 2 && p.rows > 0) out.push_back(p.rows);
    }
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

void bound_rows_per_expert_into(int n_experts, int top_k, int rows, std::span<const int> gpu_experts,
                                std::span<const int> cold_experts, const ExpertTouch& touch,
                                std::vector<double>& out) {
  const size_t n = size_t(std::max(0, n_experts));
  out.resize(n);
  std::fill(out.begin(), out.end(), 0.0);
  if (touch.distinct > 0 && touch.touched_rows > 0) {
    int placed = 0;
    const double per_cold = touch.touched_rows / double(touch.distinct);
    for (int e : cold_experts) {
      if (placed >= touch.distinct) break;
      if (e < 0 || e >= n_experts) continue;
      out[size_t(e)] = per_cold;
      ++placed;
    }
  }
  if (n_experts <= 0 || top_k <= 0 || rows <= 0 || gpu_experts.empty()) return;
  const double cold_rows = touch.touched_rows >= 0 ? touch.touched_rows : 0.0;
  const double hot_rows = std::max(0.0, double(rows) * double(top_k) - cold_rows);
  if (!(hot_rows > 0.0)) return;
  const int hot_distinct = std::min<int>(
      int(gpu_experts.size()),
      std::max(1, int(std::min<int64_t>(int64_t(gpu_experts.size()), int64_t(rows) * int64_t(top_k)))));
  const double per_hot = hot_rows / double(hot_distinct);
  int placed = 0;
  for (int e : gpu_experts) {
    if (placed >= hot_distinct) break;
    if (e < 0 || e >= n_experts) continue;
    out[size_t(e)] = per_hot;
    ++placed;
  }
}

std::vector<double> bound_rows_per_expert(int n_experts, const std::vector<int>& cold_experts,
                                          const ExpertTouch& touch) {
  std::vector<double> out(size_t(std::max(0, n_experts)), 0.0);
  if (touch.distinct <= 0 || !(touch.touched_rows > 0)) return out;
  int placed = 0;
  for (int e : cold_experts) {
    if (placed >= touch.distinct) break;
    if (e < 0 || e >= n_experts) continue;
    out[size_t(e)] = touch.touched_rows / double(touch.distinct);
    ++placed;
  }
  return out;
}

std::vector<double> bound_rows_per_expert(int n_experts, int top_k, int rows, const std::vector<int>& gpu_experts,
                                          const std::vector<int>& cold_experts, const ExpertTouch& touch) {
  std::vector<double> out;
  bound_rows_per_expert_into(n_experts, top_k, rows, gpu_experts, cold_experts, touch, out);
  return out;
}

interfaces::LayerWorkInput::ScalarExpertSummary scalar_expert_summary(int n_experts, int top_k, int rows,
                                                                      int resident_count, const ExpertTouch& touch) {
  interfaces::LayerWorkInput::ScalarExpertSummary s;
  const int E = std::max(0, n_experts);
  const int res = std::clamp(resident_count, 0, E);
  const int non_res = E - res;
  s.resident_count = res;
  s.counted_by = (touch.kind == ExpertTouchKind::measured_mean) ? interfaces::BytesCountedBy::measurement
                                                                : interfaces::BytesCountedBy::bound;
  if (E <= 0 || top_k <= 0 || rows <= 0) return s;
  if (touch.distinct > 0 && touch.touched_rows > 0.0 && non_res > 0) {
    const int placed = std::min(touch.distinct, non_res);
    s.cold_distinct = double(placed);
    s.cold_rows = touch.touched_rows * (double(placed) / double(touch.distinct));
  }
  const double cold_rows_raw = touch.touched_rows >= 0.0 ? touch.touched_rows : 0.0;
  const double hot_rows = std::max(0.0, double(rows) * double(top_k) - cold_rows_raw);
  if (hot_rows > 0.0 && res > 0) {
    const int hot_distinct =
        std::min<int>(res, std::max(1, int(std::min<int64_t>(int64_t(res), int64_t(rows) * int64_t(top_k)))));
    s.hot_distinct = double(hot_distinct);
    s.hot_rows = hot_rows;
  }
  return s;
}

std::vector<ExpertTouchSource::RecordedPoint> ExpertTouchSource::recorded_points() const {
  std::vector<RecordedPoint> out;
  for (const auto& s : series_) {
    for (const auto& pt : s.points) {
      out.push_back(RecordedPoint{s.layer, s.resident_experts, pt});
    }
  }
  return out;
}

int direct_cold_distinct_count(int n_experts, int resident_experts, int rows, int top_k,
                               const std::vector<int>& touched_ids) {
  if (n_experts <= 0 || rows <= 0 || top_k <= 0) return 0;
  const int res = std::clamp(resident_experts, 0, n_experts);
  const int n_cold = n_experts - res;
  if (n_cold <= 0) return 0;
  int cold = 0;
  for (int e : touched_ids) {
    if (e >= res && e < n_experts) ++cold;
  }
  const int64_t cap = std::min<int64_t>(int64_t(n_cold), int64_t(rows) * int64_t(top_k));
  return std::clamp(cold, 0, int(cap));
}

void ExpertTouchSource::record_per_expert(int layer, int rows, const std::vector<int>& touched_ids,
                                          const std::vector<double>& touched_rows) {
  if (rows <= 0) return;
  const LayerShape* shape = nullptr;
  for (const auto& l : layers_) {
    if (l.layer == layer) {
      shape = &l;
      break;
    }
  }
  if (!shape || shape->n_experts <= 0 || shape->top_k <= 0) return;
  const int E = shape->n_experts;
  PerExpertStats* st = nullptr;
  for (auto& s : per_expert_) {
    if (s.layer == layer && s.rows == rows) {
      st = &s;
      break;
    }
  }
  if (!st) {
    PerExpertStats s;
    s.layer = layer;
    s.rows = rows;
    s.n_experts = E;
    s.top_k = std::max(1, shape->top_k);
    s.rounds = 0;
    s.routed_rounds.assign(size_t(E), 0);
    s.total_rows.assign(size_t(E), 0.0);
    per_expert_.push_back(std::move(s));
    st = &per_expert_.back();
    // Re-fetch shape pointer (vector may have reallocated, but shape is in layers_, unaffected).
  }
  if (int(st->routed_rounds.size()) != E) {
    st->n_experts = E;
    st->routed_rounds.assign(size_t(E), 0);
    st->total_rows.assign(size_t(E), 0.0);
    st->rounds = 0;
  }
  ++st->rounds;
  const size_t n = std::min(touched_ids.size(), touched_rows.size());
  for (size_t i = 0; i < n; ++i) {
    const int e = touched_ids[i];
    const double r = touched_rows[i];
    if (e < 0 || e >= E || !(r > 0.0)) continue;
    ++st->routed_rounds[size_t(e)];
    st->total_rows[size_t(e)] += r;
  }
}

bool ExpertTouchSource::per_expert_means(int layer, int rows, std::vector<double>* q_out,
                                         std::vector<double>* h_out) const {
  for (const auto& s : per_expert_) {
    if (s.layer != layer || s.rows != rows) continue;
    if (s.rounds < 2 || s.n_experts <= 0) return false;
    if (q_out) {
      q_out->assign(size_t(s.n_experts), 0.0);
      for (int e = 0; e < s.n_experts; ++e) {
        (*q_out)[size_t(e)] = double(s.routed_rounds[size_t(e)]) / double(std::max(1, s.rounds));
      }
    }
    if (h_out) {
      h_out->assign(size_t(s.n_experts), 0.0);
      for (int e = 0; e < s.n_experts; ++e) {
        (*h_out)[size_t(e)] = s.total_rows[size_t(e)] / double(std::max(1, s.rounds));
      }
    }
    return true;
  }
  return false;
}

bool ExpertTouchSource::expert_touch_from_per_expert(int layer, int resident_experts, int rows,
                                                     ExpertTouch* out) const {
  if (!out || rows <= 0) return false;
  const LayerShape* shape = nullptr;
  for (const auto& l : layers_) {
    if (l.layer == layer) {
      shape = &l;
      break;
    }
  }
  if (!shape || shape->n_experts <= 0) return false;
  const int E = shape->n_experts;
  const int top_k = std::max(1, shape->top_k);
  const PerExpertStats* st = nullptr;
  for (const auto& s : per_expert_) {
    if (s.layer == layer && s.rows == rows) {
      st = &s;
      break;
    }
  }
  if (!st || st->rounds < 2 || st->n_experts != E) return false;
  const int res = std::clamp(resident_experts, 0, E);
  double sum_q = 0.0, sum_h = 0.0;
  for (int e = res; e < E; ++e) {
    sum_q += double(st->routed_rounds[size_t(e)]) / double(std::max(1, st->rounds));
    sum_h += st->total_rows[size_t(e)] / double(std::max(1, st->rounds));
  }
  // Hard invariants: D<=T<=r*top_k, D<=experts outside S, D==T at r==1.
  const int n_cold = E - res;
  const double cap_pairs = double(rows) * double(top_k);
  int D = int(std::llround(sum_q));
  double T = sum_h;
  // At r==1 each routed expert carries exactly one row: T==D.
  if (rows == 1) T = double(D);
  // Enforce ordering (measurement noise must not break pricing).
  D = std::clamp(D, 0, std::min(n_cold, int(std::llround(cap_pairs))));
  T = std::clamp(T, double(D), cap_pairs);
  T = std::min(T, double(D) * double(std::max(1, rows)));
  // Physical bound cap (same as physical_bound for this S).
  const int phys_D = std::min(n_cold, int(int64_t(rows) * int64_t(top_k)));
  D = std::min(D, phys_D);
  *out = ExpertTouch{D, T, ExpertTouchKind::measured_mean};
  return true;
}

const ExpertTouchPoint* ExpertTouchSource::exact_point(int layer, int resident_experts, int rows) const {
  if (rows <= 0) return nullptr;
  for (const auto& s : series_) {
    if (s.layer != layer || s.resident_experts != resident_experts) continue;
    for (const auto& pt : s.points) {
      if (pt.rows == rows) return &pt;
    }
    return nullptr;
  }
  return nullptr;
}

std::vector<ExpertTouchSource::PerExpertExport> ExpertTouchSource::export_per_expert() const {
  std::vector<PerExpertExport> out;
  for (const auto& s : per_expert_) {
    if (s.rounds < 2 || s.n_experts <= 0) continue;
    PerExpertExport e;
    e.layer = s.layer;
    e.rows = s.rows;
    e.n_experts = s.n_experts;
    e.top_k = s.top_k;
    e.rounds = s.rounds;
    e.q.assign(size_t(s.n_experts), 0.0);
    e.h.assign(size_t(s.n_experts), 0.0);
    for (int i = 0; i < s.n_experts; ++i) {
      e.q[size_t(i)] = double(s.routed_rounds[size_t(i)]) / double(std::max(1, s.rounds));
      e.h[size_t(i)] = s.total_rows[size_t(i)] / double(std::max(1, s.rounds));
    }
    out.push_back(std::move(e));
  }
  return out;
}

void ExpertTouchSource::import_per_expert(const PerExpertExport& e) {
  if (e.layer < 0 || e.rows <= 0 || e.n_experts <= 0 || e.rounds < 2) return;
  if (int(e.q.size()) != e.n_experts || int(e.h.size()) != e.n_experts) return;
  const LayerShape* shape = nullptr;
  for (const auto& l : layers_) {
    if (l.layer == e.layer) {
      shape = &l;
      break;
    }
  }
  if (!shape) {
    layers_.push_back(LayerShape{e.layer, e.n_experts, std::max(1, e.top_k)});
  }
  PerExpertStats* st = nullptr;
  for (auto& s : per_expert_) {
    if (s.layer == e.layer && s.rows == e.rows) {
      st = &s;
      break;
    }
  }
  if (!st) {
    PerExpertStats s;
    s.layer = e.layer;
    s.rows = e.rows;
    s.n_experts = e.n_experts;
    s.top_k = std::max(1, e.top_k);
    s.rounds = 0;
    s.routed_rounds.assign(size_t(e.n_experts), 0);
    s.total_rows.assign(size_t(e.n_experts), 0.0);
    per_expert_.push_back(std::move(s));
    st = &per_expert_.back();
  }
  st->n_experts = e.n_experts;
  st->top_k = std::max(1, e.top_k);
  st->rounds = e.rounds;
  st->routed_rounds.assign(size_t(e.n_experts), 0);
  st->total_rows.assign(size_t(e.n_experts), 0.0);
  for (int i = 0; i < e.n_experts; ++i) {
    const double qv = std::clamp(e.q[size_t(i)], 0.0, 1.0);
    const double hv = std::max(0.0, e.h[size_t(i)]);
    st->routed_rounds[size_t(i)] = int(std::llround(qv * double(e.rounds)));
    st->total_rows[size_t(i)] = hv * double(e.rounds);
  }
}

}  // namespace flyx::plan
