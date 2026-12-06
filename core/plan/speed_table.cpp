// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/speed_table.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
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
  if (a.varies != b.varies) return false;
  if (a.varies == MeasurementSeries::Varies::bytes) {
    if (a.device != b.device || a.link_id != b.link_id) return false;
    if (a.device != interfaces::WorkStage::Device::disk && a.host_memory_class != b.host_memory_class) return false;
    return true;
  }
  if (a.phase != b.phase || a.precision != b.precision || a.placement_id != b.placement_id ||
      a.device != b.device || a.kernel != b.kernel || a.timing_boundary != b.timing_boundary ||
      a.layer_index != b.layer_index || a.cpu_threads != b.cpu_threads) {
    return false;
  }
  return a.varies == MeasurementSeries::Varies::rows ? (a.fixed_context_pos == b.fixed_context_pos)
                                                     : (a.fixed_rows == b.fixed_rows);
}

void finalize_logical_series(LogicalMeasurementSeries& ls) {
  if (ls.raw.empty()) return;
  std::sort(ls.raw.begin(), ls.raw.end(),
            [](const MeasurementSeries::Point& a, const MeasurementSeries::Point& b) {
              if (a.work != b.work) return a.work < b.work;
              return a.ms > b.ms;
            });
  for (const auto& p : ls.raw) {
    if (!ls.points.empty() && work_near(p.work, ls.points.back().work)) {
      if (std::fabs(p.ms - ls.points.back().ms) > 1e-12) {
        ls.broken = true;
        const double ratio = ls.points.back().ms > 0 ? (p.ms / ls.points.back().ms) : 0.0;
        ls.contradictions.push_back({p, ls.points.back(), ratio});
      }
      continue;
    }
    ls.points.push_back(p);
  }
  const size_t m = ls.points.size();
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = i + 1; j < m; ++j) {
      const auto& lo = ls.points[i];
      const auto& hi = ls.points[j];
      const double rate_lo = lo.ms / lo.work;
      const double rate_hi = hi.ms / hi.work;
      const bool breaks_a = hi.ms < lo.ms - 1e-12;
      const bool breaks_b = rate_hi > rate_lo * (1.0 + 1e-12);
      if (breaks_a || breaks_b) {
        ls.broken = true;
        const double ratio =
            breaks_a ? (lo.ms > 0 ? hi.ms / lo.ms : 0.0) : (rate_lo > 0 ? rate_hi / rate_lo : 0.0);
        ls.contradictions.push_back({lo, hi, ratio});
      }
    }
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

SpeedTableValue PcieRates::at(bool h2d, bool pinned, double bytes, bool* interpolated) const {
  if (interpolated) *interpolated = false;
  const std::vector<Point>* lane = nullptr;
  if (h2d) {
    lane = pinned ? &h2d_pinned : &h2d_pageable;
  } else {
    lane = pinned ? &d2h_pinned : &d2h_pageable;
  }
  if (lane->empty() || !(std::isfinite(bytes) && bytes >= 0)) return unknown();
  // Exact point first (zero-byte copies match a zero point only).
  for (const auto& p : *lane) {
    if (p.bytes == bytes && finite_positive(p.rate.value)) {
      SpeedTableValue t = p.rate;
      t.interpolated = false;
      return t;
    }
  }
  if (bytes == 0) return unknown();
  // Exact observed size is tagged measurement above. Any other size uses the
  // two-rule conservative bound on the lane and is NEVER tagged as measured
  // (counted_by = physics_estimate, interpolated = true). Contradicted lanes
  // yield unknown.
  LogicalMeasurementSeries lane_series;
  lane_series.varies = MeasurementSeries::Varies::bytes;
  lane_series.device = h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
  lane_series.host_memory_class = pinned ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  int total_samples = 0;
  std::string scope_label;
  for (const auto& p : *lane) {
    if (!finite_positive(p.rate.value) || !std::isfinite(p.bytes) || !(p.bytes > 0)) continue;
    MeasurementSeries::Point pt;
    pt.bytes = p.bytes;
    pt.work = p.bytes;
    pt.ms = p.bytes / p.rate.value;
    pt.sample_count = p.rate.sample_count;
    lane_series.raw.push_back(pt);
    total_samples += p.rate.sample_count;
    if (scope_label.empty()) scope_label = p.rate.scope;
  }
  if (lane_series.raw.empty()) return unknown();
  finalize_logical_series(lane_series);
  const TwoRuleSeriesBound bound = evaluate_two_rule_series_bound(lane_series, bytes);
  if (!bound.ok || !(bound.bound_ms > 0)) return unknown();
  SpeedTableValue t;
  t.value = bytes / bound.bound_ms;
  if (!finite_positive(t.value)) return unknown();
  t.counted_by = TimeCountedBy::physics_estimate;
  t.sample_count = total_samples;
  t.scope = scope_label;
  t.interpolated = true;
  if (interpolated) *interpolated = true;
  return t;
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
    out.back().broken = false;
    return out.back();
  };

  for (const auto& ms : speed.measurement_series) {
    LogicalMeasurementSeries key;
    key.varies = ms.varies;
    key.phase = ms.phase;
    key.precision = ms.precision;
    key.placement_id = ms.placement_id;
    key.device = ms.device;
    key.kernel = ms.kernel;
    key.timing_boundary = ms.timing_boundary;
    key.layer_index = ms.layer_index;
    key.cpu_threads = ms.cpu_threads;
    key.fixed_rows = ms.fixed_rows;
    key.fixed_context_pos = ms.fixed_context_pos;
    key.host_memory_class = (ms.device == interfaces::WorkStage::Device::disk) ? HostMemoryClass::pinned
                                                                               : ms.host_memory_class;
    key.link_id = ms.link_id;

    if (ms.varies == MeasurementSeries::Varies::bytes) {
      using Device = interfaces::WorkStage::Device;
      if (ms.device != Device::pcie_h2d && ms.device != Device::pcie_d2h && ms.device != Device::disk &&
          ms.device != Device::host_ram_stage) {
        continue;
      }
      LogicalMeasurementSeries& target = find_or_add(key);
      for (const auto& pt : ms.points) {
        const double b = pt.bytes > 0 ? pt.bytes : pt.work;
        if (!(b > 0) || !std::isfinite(pt.ms) || pt.ms < 0) continue;
        // Fix 8: positive-byte zero-duration transfer samples are rejected at
        // this single ingestion point with a diagnostic; they can never
        // authorize or infer a zero-cost bound.
        if (!is_valid_transfer_point(b, pt.ms, nullptr)) continue;
        MeasurementSeries::Point norm = pt;
        norm.bytes = b;
        norm.work = b;
        target.raw.push_back(norm);
      }
    } else {
      LogicalMeasurementSeries& target = find_or_add(key);
      for (const auto& pt : ms.points) {
        if (!(pt.work > 0) || !std::isfinite(pt.ms) || pt.ms < 0) continue;
        if (ms.varies == MeasurementSeries::Varies::rows) {
          if (pt.rows <= 0 || pt.context_pos != ms.fixed_context_pos) continue;
        } else {
          if (pt.rows != ms.fixed_rows || pt.context_pos < 0 || pt.context_length < 0) continue;
        }
        target.raw.push_back(pt);
      }
    }
  }

  auto ingest_pcie_lane = [&](interfaces::WorkStage::Device dev, HostMemoryClass mem_class,
                              const std::vector<PcieRates::Point>& lane) {
    LogicalMeasurementSeries key;
    key.varies = MeasurementSeries::Varies::bytes;
    key.device = dev;
    key.host_memory_class = mem_class;
    for (const auto& p : lane) {
      if (p.rate.counted_by != TimeCountedBy::measurement) continue;
      if (!finite_positive(p.rate.value) || !std::isfinite(p.bytes) || !(p.bytes > 0)) continue;
      LogicalMeasurementSeries& target = find_or_add(key);
      MeasurementSeries::Point pt;
      pt.bytes = p.bytes;
      pt.work = p.bytes;
      pt.ms = p.bytes / p.rate.value;
      pt.sample_count = p.rate.sample_count;
      target.raw.push_back(pt);
    }
  };
  ingest_pcie_lane(interfaces::WorkStage::Device::pcie_h2d, HostMemoryClass::pinned, speed.pcie.h2d_pinned);
  ingest_pcie_lane(interfaces::WorkStage::Device::pcie_h2d, HostMemoryClass::pageable, speed.pcie.h2d_pageable);
  ingest_pcie_lane(interfaces::WorkStage::Device::pcie_d2h, HostMemoryClass::pinned, speed.pcie.d2h_pinned);
  ingest_pcie_lane(interfaces::WorkStage::Device::pcie_d2h, HostMemoryClass::pageable, speed.pcie.d2h_pageable);

  for (auto& ls : out) finalize_logical_series(ls);
  return out;
}

TwoRuleSeriesBound evaluate_two_rule_series_bound(const LogicalMeasurementSeries& ls, double w) {
  TwoRuleSeriesBound out;
  if (ls.broken || ls.points.empty() || !(w > 0) || !std::isfinite(w)) return out;
  const std::string axis = (ls.varies == MeasurementSeries::Varies::bytes) ? "bytes=" : "w=";
  const size_t m = ls.points.size();
  if (w < ls.points.front().work) {
    out.ok = true;
    out.bound_ms = ls.points.front().ms;
    out.linear_interp_ms = 0.0;
    out.sample_count = ls.points.front().sample_count;
    out.spread_ms = ls.points.front().spread_ms;
    out.basis = "rule(a) from series point " + axis + fmt_series_num(ls.points.front().work) + " (" +
                fmt_series_num(ls.points.front().ms) + " ms)";
    return out;
  }
  if (w > ls.points.back().work) {
    out.ok = true;
    out.bound_ms = ls.points.back().ms * (w / ls.points.back().work);
    out.linear_interp_ms = 0.0;
    out.sample_count = ls.points.back().sample_count;
    out.spread_ms = ls.points.back().spread_ms;
    out.basis = "rule(b) from series point " + axis + fmt_series_num(ls.points.back().work) + " (" +
                fmt_series_num(ls.points.back().ms) + " ms)";
    return out;
  }
  for (size_t k = 0; k + 1 < m; ++k) {
    if (ls.points[k].work < w && w < ls.points[k + 1].work) {
      const auto& lo = ls.points[k];
      const auto& hi = ls.points[k + 1];
      const double bound_a = hi.ms;
      const double bound_b = lo.ms * (w / lo.work);
      out.ok = true;
      out.bound_ms = std::min(bound_a, bound_b);
      out.linear_interp_ms = lo.ms + (hi.ms - lo.ms) * ((w - lo.work) / (hi.work - lo.work));
      out.sample_count = (bound_b < bound_a) ? lo.sample_count : hi.sample_count;
      out.spread_ms = (bound_b < bound_a) ? lo.spread_ms : hi.spread_ms;
      out.basis = std::string(bound_b < bound_a ? "rule(b)" : "rule(a)") + " over [" + axis +
                  fmt_series_num(lo.work) + " (" + fmt_series_num(lo.ms) + " ms), " + axis +
                  fmt_series_num(hi.work) + " (" + fmt_series_num(hi.ms) + " ms)]";
      return out;
    }
  }
  return out;
}

}  // namespace flyx::plan

namespace flyx::interfaces {

ExpertRowCounts ExpertRowCounts::uniform_estimate(int layers, int n_experts, double rows, int top_k) {
  ExpertRowCounts out;
  out.rows_per_expert.assign(size_t(std::max(0, layers)),
                             std::vector<double>(size_t(std::max(0, n_experts)), 0.0));
  if (layers <= 0 || n_experts <= 0 || !(rows > 0) || top_k <= 0) return out;
  out.counted_by = interfaces::BytesCountedBy::estimate;
  const double per_expert = rows * double(top_k) / double(n_experts);
  for (auto& layer : out.rows_per_expert) std::fill(layer.begin(), layer.end(), per_expert);
  return out;
}

}  // namespace flyx::interfaces
