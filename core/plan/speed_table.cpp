// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/speed_table.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace flyx::plan {
namespace {

SpeedTableValue unknown() { return SpeedTableValue{}; }

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

bool work_near(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(1.0, b); }

std::string fmt_series_num(double v) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.6g", v);
  return buf;
}

bool same_series_scope_key(const LogicalMeasurementSeries& a, const LogicalMeasurementSeries& b) {
  if (a.batch != b.batch) return false;  // single vs fused_decode measurements never merge
  if (a.varies != b.varies) return false;
  if (a.varies == MeasurementSeries::Varies::bytes) {
    // TransferScope: direction + host memory class (one PCIe link per GPU).
    const TransferScope sa{a.device, (a.device == interfaces::WorkStage::Device::disk)
                                          ? HostMemoryClass::pinned
                                          : a.host_memory_class};
    const TransferScope sb{b.device, (b.device == interfaces::WorkStage::Device::disk)
                                          ? HostMemoryClass::pinned
                                          : b.host_memory_class};
    return sa == sb;
  }
  // KernelScope: kernel + LayerDims (exact struct equality) + device +
  // dtype/precision (+ cpu_threads for CPU stages; GPU kernels ignore it).
  // The varying axis is not keyed; placement_id, layer_index,
  // timing_boundary/stage_id, and phase are NEVER keyed. (Empty kernels never
  // match at lookup; scope keys compare structurally.)
  const KernelScope ka{a.kernel, a.dims, a.device, a.precision, a.cpu_threads};
  const KernelScope kb{b.kernel, b.dims, b.device, b.precision, b.cpu_threads};
  if (!(ka == kb)) return false;
  if (a.context_independent != b.context_independent || a.rows_interpolable != b.rows_interpolable) {
    return false;
  }
  return a.varies == MeasurementSeries::Varies::rows ? (a.fixed_context_pos == b.fixed_context_pos)
                                                     : (a.fixed_rows == b.fixed_rows);
}

bool is_spread_noise_pair(const MeasurementSeries::Point& lo, const MeasurementSeries::Point& hi,
                          bool is_rule_a) {
  const double spread_lo = std::max(0.0, lo.max_ms - lo.min_ms);
  const double spread_hi = std::max(0.0, hi.max_ms - hi.min_ms);
  constexpr double kEventQuantMs = 0.015;  // 15 us WDDM/GPU-event timer quantization floor on sub-20us launches
  if (is_rule_a) {
    return (lo.min_ms - hi.max_ms) <= (spread_lo + spread_hi + kEventQuantMs);
  }
  const double scale = (lo.work > 0) ? (hi.work / lo.work) : 1.0;
  return (hi.min_ms - scale * lo.max_ms) <= (scale * spread_lo + spread_hi + kEventQuantMs);
}

void finalize_logical_series(LogicalMeasurementSeries& ls) {
  if (ls.raw.empty()) return;
  std::sort(ls.raw.begin(), ls.raw.end(),
            [](const MeasurementSeries::Point& a, const MeasurementSeries::Point& b) {
              if (a.work != b.work) return a.work < b.work;
              return a.max_ms > b.max_ms;
            });
  for (const auto& p : ls.raw) {
    if (!ls.points.empty() && work_near(p.work, ls.points.back().work)) {
      // Same work: merge into the covering interval (conservative). A mismatch
      // here is measurement noise at one size, not a work-axis rule break.
      auto& back = ls.points.back();
      back.min_ms = std::min(back.min_ms, p.min_ms);
      back.max_ms = std::max(back.max_ms, p.max_ms);
      back.sample_count += p.sample_count;
      back.rows = std::min(back.rows, p.rows);
      back.context_pos = std::min(back.context_pos, p.context_pos);
      continue;
    }
    ls.points.push_back(p);
  }
  const size_t m = ls.points.size();
  ls.excluded.assign(m, 0);
  ls.interval_b_dropped.assign(m > 0 ? m - 1 : 0, 0);
  // Per-pair AdjacentPointCheck (Fix 2), evaluated ONLY when both points have
  // sample_count >= 2. A rule (a) break excludes BOTH points from bounds;
  // a rule (b) break drops only that interval's rule (b) ray. Both emit a
  // MeasuredTimeDiff(narrower_pass) via contradictions (diagnosis only).
  for (size_t i = 0; i + 1 < m; ++i) {
    auto& lo = ls.points[i];
    auto& hi = ls.points[i + 1];
    if (lo.sample_count < 2 || hi.sample_count < 2) continue;
    if (!(lo.work > 0) || !(hi.work > lo.work) || !std::isfinite(lo.work) || !std::isfinite(hi.work)) continue;
    AdjacentPointCheck check;
    check.total_time_rule_ok = !(hi.max_ms < lo.min_ms - 1e-12);
    check.per_unit_rule_ok = !(hi.min_ms / hi.work > lo.max_ms / lo.work * (1.0 + 1e-12));
    if (!check.total_time_rule_ok) {
      if (!is_spread_noise_pair(lo, hi, /*is_rule_a=*/true)) {
        ls.excluded[i] = 1;
        ls.excluded[i + 1] = 1;
        const double ratio = lo.max_ms > 0 ? hi.max_ms / lo.max_ms : 0.0;
        ls.contradictions.push_back({lo, hi, ratio});
      }
    }
    if (!check.per_unit_rule_ok) {
      ls.interval_b_dropped[i] = 1;
      if (!is_spread_noise_pair(lo, hi, /*is_rule_a=*/false)) {
        const double rate_lo = lo.max_ms / lo.work;
        const double rate_hi = hi.min_ms / hi.work;
        const double ratio = rate_lo > 0 ? rate_hi / rate_lo : 0.0;
        ls.contradictions.push_back({lo, hi, ratio});
      }
    }
  }
  ls.healthy_indices.clear();
  ls.healthy_indices.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    if (i < ls.excluded.size() && ls.excluded[i]) continue;
    if (ls.points[i].sample_count < 2) continue;
    if (!(ls.points[i].work > 0) || !std::isfinite(ls.points[i].work)) continue;
    ls.healthy_indices.push_back(i);
  }
}

}  // namespace

bool is_valid_transfer_point(double bytes, double ms, std::string* diagnostic) {
  if (bytes > 0 && !(ms > 0)) {
    if (diagnostic) {
      char buf[160];
      std::snprintf(buf, sizeof(buf),
                    "rejected transfer sample: bytes=%.6g with non-positive ms=%.6g "
                    "(positive bytes need positive time)",
                    bytes, ms);
      *diagnostic = buf;
    }
    return false;
  }
  return true;
}

bool insert_measurement_series(SpeedTable& speed, const MeasurementSeries& entry,
                                     std::string* diagnostic) {
  bool stored_any = false;
  for (const auto& pt : entry.points) {
    const double w = entry.varies == MeasurementSeries::Varies::bytes
                         ? (pt.bytes > 0 ? pt.bytes : pt.work)
                         : pt.work;
    // Fix 8 runs once here, at the single insert point: positive-byte
    // zero/non-positive-duration transfer samples are rejected with a
    // diagnostic and never authorize or infer a bound. Both ends of the
    // measured interval must be positive.
    if (entry.varies == MeasurementSeries::Varies::bytes) {
      if (!is_valid_transfer_point(w, pt.min_ms, diagnostic)) continue;
      if (!is_valid_transfer_point(w, pt.max_ms, diagnostic)) continue;
    }
    // Basic sanity for every point: finite positive work coordinate, finite
    // non-negative ordered time interval, sane shape coordinates. Zero time is
    // stored (pricing refuses it as a physics contradiction); negative time is
    // rejected. Sample counts below zero are rejected; sample_count < 2 stays
    // stored but never authorizes (Q2).
    if (!(w > 0) || !std::isfinite(w)) {
      if (diagnostic) *diagnostic = "rejected series point: non-positive or non-finite work coordinate";
      continue;
    }
    if (!std::isfinite(pt.min_ms) || !std::isfinite(pt.max_ms) || pt.min_ms < 0 ||
        pt.max_ms < pt.min_ms) {
      if (diagnostic) *diagnostic = "rejected series point: non-finite, negative, or unordered interval";
      continue;
    }
    if (pt.sample_count < 0) {
      if (diagnostic) *diagnostic = "rejected series point: negative sample_count";
      continue;
    }
    if (pt.rows < 0 || pt.context_pos < 0 || pt.context_length < 0) {
      if (diagnostic) *diagnostic = "rejected series point: negative shape coordinate";
      continue;
    }
    MeasurementSeries* target = nullptr;
    for (auto& existing : speed.measurement_series) {
      if (existing.batch != entry.batch) continue;
      if (existing.varies != entry.varies) continue;
      if (existing.varies == MeasurementSeries::Varies::bytes) {
        // TransferScope: direction + host memory class.
        const TransferScope ta{entry.device, (entry.device == interfaces::WorkStage::Device::disk)
                                                 ? HostMemoryClass::pinned
                                                 : entry.host_memory_class};
        const TransferScope tb{existing.device, (existing.device == interfaces::WorkStage::Device::disk)
                                                    ? HostMemoryClass::pinned
                                                    : existing.host_memory_class};
        if (!(ta == tb)) continue;
      } else {
        // KernelScope: kernel + LayerDims + device + precision (+ cpu_threads
        // for CPU stages; GPU kernels ignore it). placement_id, layer_index,
        // timing_boundary, and phase never keyed. (Empty kernels never match
        // at lookup; scope keys compare structurally.)
        const KernelScope ka{entry.kernel, entry.dims, entry.device, entry.precision,
                             entry.cpu_threads};
        const KernelScope kb{existing.kernel, existing.dims, existing.device, existing.precision,
                             existing.cpu_threads};
        if (!(ka == kb)) continue;
        if (existing.fixed_rows != entry.fixed_rows || existing.fixed_context_pos != entry.fixed_context_pos ||
            existing.context_independent != entry.context_independent ||
            existing.rows_interpolable != entry.rows_interpolable) {
          continue;
        }
      }
      target = &existing;
      break;
    }
    if (!target) {
      speed.measurement_series.push_back(entry);
      speed.measurement_series.back().points.clear();
      target = &speed.measurement_series.back();
    }
    MeasurementSeries::Point norm = pt;
    if (entry.varies == MeasurementSeries::Varies::bytes) {
      norm.bytes = w;
      norm.work = w;
    } else {
      norm.work = w;
    }
    target->points.push_back(norm);
    stored_any = true;
  }
  return stored_any;
}

bool record_residency_point(SpeedTable& speed, ResidencySeries::Direction direction, double bytes, double min_ms,
                            double max_ms, int sample_count, std::string* diagnostic) {
  // Same validation as transfer points: positive bytes need positive time,
  // finite non-negative ordered interval, non-negative samples.
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (diagnostic) *diagnostic = "rejected residency point: non-positive or non-finite bytes";
    return false;
  }
  if (!is_valid_transfer_point(bytes, min_ms, diagnostic)) return false;
  if (!is_valid_transfer_point(bytes, max_ms, diagnostic)) return false;
  if (!std::isfinite(min_ms) || !std::isfinite(max_ms) || min_ms < 0 || max_ms < min_ms) {
    if (diagnostic) *diagnostic = "rejected residency point: non-finite, negative, or unordered interval";
    return false;
  }
  if (sample_count < 0) {
    if (diagnostic) *diagnostic = "rejected residency point: negative sample_count";
    return false;
  }
  ResidencySeries* target = nullptr;
  for (auto& existing : speed.residency_series) {
    if (existing.direction == direction) {
      target = &existing;
      break;
    }
  }
  if (!target) {
    speed.residency_series.push_back(ResidencySeries{direction, {}});
    target = &speed.residency_series.back();
  }
  target->points.push_back(ResidencySeries::Point{bytes, min_ms, max_ms, sample_count});
  return true;
}

bool record_row_buffer_point(SpeedTable& speed, bool is_free, double bytes, double min_ms, double max_ms,
                             int sample_count, std::string* diagnostic, bool serving) {
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (diagnostic) *diagnostic = "rejected row_buffer point: non-positive or non-finite bytes";
    return false;
  }
  if (!is_valid_transfer_point(bytes, min_ms, diagnostic)) return false;
  if (!is_valid_transfer_point(bytes, max_ms, diagnostic)) return false;
  if (!std::isfinite(min_ms) || !std::isfinite(max_ms) || min_ms < 0 || max_ms < min_ms) {
    if (diagnostic) *diagnostic = "rejected row_buffer point: non-finite, negative, or unordered interval";
    return false;
  }
  if (sample_count < 0) {
    if (diagnostic) *diagnostic = "rejected row_buffer point: negative sample_count";
    return false;
  }
  auto& dst = serving ? (is_free ? speed.serving_row_buffer_free_points : speed.serving_row_buffer_alloc_points)
                      : (is_free ? speed.row_buffer_free_points : speed.row_buffer_alloc_points);
  dst.push_back(ResidencySeries::Point{bytes, min_ms, max_ms, sample_count});
  return true;
}

bool record_decode_graph_point(SpeedTable& speed, const std::string& placement_id, int rows, int64_t context_pos,
                               double min_ms, double max_ms, int sample_count, std::string* diagnostic) {
  if (placement_id.empty() || rows <= 0 || rows > 64 || context_pos < 0) {
    if (diagnostic) *diagnostic = "rejected decode-graph point: bad placement/rows/ctx";
    return false;
  }
  if (!(min_ms > 0) || !(max_ms >= min_ms) || !std::isfinite(min_ms) || !std::isfinite(max_ms)) {
    if (diagnostic) *diagnostic = "rejected decode-graph point: non-positive or unordered ms";
    return false;
  }
  if (sample_count < 1) {
    if (diagnostic) *diagnostic = "rejected decode-graph point: sample_count < 1";
    return false;
  }
  for (auto& e : speed.measured_decode_graphs) {
    if (e.placement_id == placement_id && e.rows == rows && e.context_pos == context_pos) {
      e.min_ms = std::min(e.min_ms, min_ms);
      e.max_ms = std::max(e.max_ms, max_ms);
      e.sample_count += sample_count;
      ++speed.version;
      return true;
    }
  }
  speed.measured_decode_graphs.push_back(
      SpeedTable::DecodeGraphSample{placement_id, rows, context_pos, min_ms, max_ms, sample_count});
  ++speed.version;
  return true;
}

const SpeedTable::DecodeGraphSample* find_decode_graph(const SpeedTable& speed, const std::string& placement_id,
                                                       int rows, int64_t context_pos) {
  const SpeedTable::DecodeGraphSample* best = nullptr;
  for (const auto& e : speed.measured_decode_graphs) {
    if (e.placement_id != placement_id || e.rows != rows) continue;
    // Decode time grows slowly with KV length; accept within 2048 positions
    // (covers steady-decode drift; F1 gate validates 2K and 32K separately).
    if (std::llabs(e.context_pos - context_pos) > 2048) continue;
    if (!best || e.sample_count > best->sample_count) best = &e;
  }
  return best;
}

double dtype_bytes(int32_t dtype) {
  switch (dtype) {
    case FLYX_DT_BF16:
    case FLYX_DT_F16:
      return 2.0;
    case FLYX_DT_F32:
    case FLYX_DT_I32:
    case FLYX_DT_U32:
      return 4.0;
    case FLYX_DT_F64:
    case FLYX_DT_I64:
      return 8.0;
    case FLYX_DT_U8:
    case FLYX_DT_F8E4M3:
      return 1.0;
    case FLYX_DT_NVFP4:
    case FLYX_DT_GGML_MXFP4:
      return 0.5625;  // 4.5 bits: 0.5 value bits plus amortized scales
    default:
      break;
  }
  if (dtype >= FLYX_DT_GGML_Q4_0 && dtype <= FLYX_DT_GGML_Q8_0) {
    const int32_t values = flyx_block_values(dtype);
    const int32_t bytes = flyx_block_bytes(dtype);
    if (values > 0 && bytes > 0) return double(bytes) / double(values);
  }
  if ((dtype >= FLYX_DT_GGML_Q2_K && dtype <= FLYX_DT_GGML_IQ4_XS) || dtype == FLYX_DT_GGML_NVFP4 ||
      dtype == FLYX_DT_GGML_Q2_0) {
    const int32_t values = flyx_block_values(dtype);
    const int32_t bytes = flyx_block_bytes(dtype);
    if (values > 0 && bytes > 0) return double(bytes) / double(values);
  }
  return 2.0;
}

std::vector<LogicalMeasurementSeries> build_measurement_series_index(const SpeedTable& speed) {
  std::vector<LogicalMeasurementSeries> out;
  auto find_or_add = [&](const LogicalMeasurementSeries& key) -> LogicalMeasurementSeries& {
    for (auto& existing : out) {
      if (same_series_scope_key(existing, key)) return existing;
    }
    out.push_back(key);
    out.back().raw.clear();
    out.back().points.clear();
    out.back().contradictions.clear();
    out.back().excluded.clear();
    out.back().interval_b_dropped.clear();
    out.back().healthy_indices.clear();
    return out.back();
  };

  for (const auto& ms : speed.measurement_series) {
    LogicalMeasurementSeries key;
    key.varies = ms.varies;
    key.batch = ms.batch;
    key.phase = ms.phase;
    key.precision = ms.precision;
    key.placement_id = ms.placement_id;
    key.device = ms.device;
    key.kernel = ms.kernel;
    key.timing_boundary = ms.timing_boundary;
    key.layer_index = ms.layer_index;
    key.cpu_threads = ms.cpu_threads;
    key.dims = ms.dims;
    key.fixed_rows = ms.fixed_rows;
    key.fixed_context_pos = ms.fixed_context_pos;
    key.context_independent = ms.context_independent;
    key.rows_interpolable = ms.rows_interpolable;
    key.host_memory_class = (ms.device == interfaces::WorkStage::Device::disk) ? HostMemoryClass::pinned
                                                                               : ms.host_memory_class;

    if (ms.varies == MeasurementSeries::Varies::bytes) {
      using Device = interfaces::WorkStage::Device;
      if (ms.device != Device::pcie_h2d && ms.device != Device::pcie_d2h && ms.device != Device::disk &&
          ms.device != Device::host_ram_stage) {
        continue;
      }
      LogicalMeasurementSeries& target = find_or_add(key);
      for (const auto& pt : ms.points) {
        const double b = pt.bytes > 0 ? pt.bytes : pt.work;
        // Basic sanity only (Fix 8 validation lives in the insert entry):
        // positive size, finite non-negative ordered interval.
        if (!(b > 0) || !std::isfinite(pt.min_ms) || !std::isfinite(pt.max_ms) || pt.min_ms < 0 ||
            pt.max_ms < pt.min_ms) {
          continue;
        }
        MeasurementSeries::Point norm = pt;
        norm.bytes = b;
        norm.work = b;
        target.raw.push_back(norm);
      }
    } else {
      LogicalMeasurementSeries& target = find_or_add(key);
      for (const auto& pt : ms.points) {
        if (!(pt.work > 0) || !std::isfinite(pt.min_ms) || !std::isfinite(pt.max_ms) || pt.min_ms < 0 ||
            pt.max_ms < pt.min_ms) {
          continue;
        }
        if (ms.varies == MeasurementSeries::Varies::rows) {
          if (pt.rows <= 0 || pt.context_pos != ms.fixed_context_pos) continue;
        } else {
          if (pt.rows != ms.fixed_rows || pt.context_pos < 0 || pt.context_length < 0) continue;
        }
        target.raw.push_back(pt);
      }
    }
  }

  for (auto& ls : out) finalize_logical_series(ls);
  return out;
}

TwoRuleSeriesBound evaluate_two_rule_series_bound(const LogicalMeasurementSeries& ls, double w,
                                                  bool build_basis) {
  TwoRuleSeriesBound out;
  if (ls.points.empty() || !(w > 0) || !std::isfinite(w)) return out;
  // Use precomputed healthy indices when populated (zero heap allocations);
  // fall back to a scan only if a caller constructed a LogicalMeasurementSeries
  // manually without build_measurement_series_index.
  std::vector<size_t> fallback_h;
  const std::vector<size_t>* h_ptr = &ls.healthy_indices;
  if (ls.healthy_indices.empty()) {
    for (size_t i = 0; i < ls.points.size(); ++i) {
      if (i < ls.excluded.size() && ls.excluded[i]) continue;
      if (ls.points[i].sample_count < 2) continue;
      if (!(ls.points[i].work > 0) || !std::isfinite(ls.points[i].work)) continue;
      fallback_h.push_back(i);
    }
    h_ptr = &fallback_h;
  }
  const auto& h = *h_ptr;
  if (h.empty()) return out;
  const char* axis_cstr = (ls.varies == MeasurementSeries::Varies::bytes) ? "bytes=" : "w=";
  // Exact-work query against a healthy point: either a calibrated multi-work
  // axis (points.size() >= 2), or a context_length series where >= 2 distinct
  // context positions share constant sparse QSA work (e.g. ctx > token_budget).
  bool distinct_context_merged = false;
  if (ls.varies == MeasurementSeries::Varies::context_length && ls.points.size() == 1 && ls.raw.size() >= 2) {
    for (size_t i = 1; i < ls.raw.size(); ++i) {
      if (ls.raw[i].context_pos != ls.raw[0].context_pos) {
        distinct_context_merged = true;
        break;
      }
    }
  }
  if (ls.points.size() >= 2 || distinct_context_merged) {
    double eq_ms = -1.0;
    int eq_count = 0;
    double eq_min = 0;
    double eq_max = 0;
    for (size_t i : h) {
      if (work_near(ls.points[i].work, w) && ls.points[i].max_ms > eq_ms) {
        eq_ms = ls.points[i].max_ms;
        eq_count = ls.points[i].sample_count;
        eq_min = ls.points[i].min_ms;
        eq_max = ls.points[i].max_ms;
      }
    }
    if (eq_ms >= 0.0) {
      out.ok = true;
      out.bound_ms = eq_ms;
      out.noise_ms = std::max(0.0, eq_max - eq_min);
      out.linear_interp_ms = 0.0;
      out.sample_count = eq_count;
      out.min_ms = eq_min;
      out.max_ms = eq_max;
      out.seg_w_lo = w;
      out.seg_w_hi = w;
      out.seg_tag = 1;
      if (build_basis) {
        out.basis = std::string("rule(a) from series point ") + axis_cstr + fmt_series_num(w) + " (" +
                    fmt_series_num(eq_ms) + " ms)";
      }
      return out;
    }
  }
  auto is_dropped = [&](size_t a, size_t b) {
    for (size_t k = 0; k + 1 < ls.points.size(); ++k) {
      if (k < ls.interval_b_dropped.size() && ls.interval_b_dropped[k] &&
          work_near(ls.points[k].work, ls.points[a].work) &&
          work_near(ls.points[k + 1].work, ls.points[b].work)) {
        return true;
      }
    }
    return false;
  };
  const size_t f = h.front(), b = h.back();
  // Section 5 Build Step 5: NEVER extrapolate below the first healthy point or
  // above the last healthy point. Refusal names the missing scope at caller.
  if (w < ls.points[f].work) {
    return out;
  }
  if (w > ls.points[b].work) {
    return out;
  }
  for (size_t k = 0; k + 1 < h.size(); ++k) {
    const size_t loi = h[k], hii = h[k + 1];
    if (ls.points[loi].work < w && w < ls.points[hii].work) {
      const auto& lo = ls.points[loi];
      const auto& hi = ls.points[hii];
      const double bound_a = std::max(lo.max_ms, hi.max_ms);
      const bool dropped = is_dropped(loi, hii);
      const double scale = (lo.work > 0) ? (w / lo.work) : 1.0;
      const double bound_b = dropped ? bound_a : lo.max_ms * scale;
      out.ok = true;
      out.bound_ms = std::min(bound_a, bound_b);
      out.linear_interp_ms = lo.max_ms + (hi.max_ms - lo.max_ms) * ((w - lo.work) / (hi.work - lo.work));
      const bool use_b = !dropped && bound_b < bound_a;
      out.sample_count = use_b ? lo.sample_count : hi.sample_count;
      out.min_ms = use_b ? lo.min_ms : hi.min_ms;
      out.max_ms = use_b ? lo.max_ms : hi.max_ms;
      out.noise_ms = use_b ? (std::max(0.0, lo.max_ms - lo.min_ms) * scale) : std::max(0.0, hi.max_ms - hi.min_ms);
      if (dropped || !(lo.max_ms > 0) || !(lo.work > 0)) {
        out.seg_w_lo = std::nextafter(lo.work, hi.work);
        out.seg_w_hi = hi.work;
        out.seg_tag = 3;
      } else {
        const double w_kink = hi.max_ms * lo.work / lo.max_ms;
        if (use_b) {
          out.seg_w_lo = lo.work;
          out.seg_w_hi = std::min(w_kink, hi.work);
          out.seg_tag = 2;
        } else {
          out.seg_w_lo = std::max(lo.work, w_kink);
          out.seg_w_hi = hi.work;
          out.seg_tag = 3;
        }
      }
      if (build_basis) {
        out.basis = std::string(use_b ? "rule(b)" : "rule(a)") + " over [" + axis_cstr +
                    fmt_series_num(lo.work) + " (" + fmt_series_num(lo.max_ms) + " ms), " + axis_cstr +
                    fmt_series_num(hi.work) + " (" + fmt_series_num(hi.max_ms) + " ms)]";
      }
      return out;
    }
  }
  return out;
}

}  // namespace flyx::plan
