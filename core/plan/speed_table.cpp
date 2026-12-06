// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/speed_table.h"

#include <algorithm>
#include <cmath>

namespace flyx::plan {
namespace {

SpeedTableValue physics(double value, const char* scope) {
  SpeedTableValue t;
  t.value = value;
  t.counted_by = TimeCountedBy::physics_estimate;
  t.sample_count = 0;
  t.scope = scope ? scope : "";
  t.interpolated = false;
  return t;
}

SpeedTableValue unknown() { return SpeedTableValue{}; }

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

}  // namespace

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
  // A single nominal point serves any size at its rate (labeled
  // interpolated where the size differs); measured lanes interpolate
  // between bracketing points only.
  std::vector<const Point*> finite;
  for (const auto& p : *lane) {
    if (finite_positive(p.rate.value) && std::isfinite(p.bytes) && p.bytes >= 0) finite.push_back(&p);
  }
  if (finite.empty()) return unknown();
  if (finite.size() == 1) {
    SpeedTableValue t = finite[0]->rate;
    t.interpolated = (bytes != finite[0]->bytes);
    if (interpolated) *interpolated = t.interpolated;
    return t;
  }
  const Point* lo = nullptr;
  const Point* hi = nullptr;
  for (const auto& p : *lane) {
    if (!finite_positive(p.rate.value) || !std::isfinite(p.bytes) || p.bytes < 0) continue;
    if (p.bytes < bytes && (!lo || p.bytes > lo->bytes)) lo = &p;
    if (p.bytes > bytes && (!hi || p.bytes < hi->bytes)) hi = &p;
  }
  if (lo && hi && hi->bytes > lo->bytes) {
    const double slope = (hi->rate.value - lo->rate.value) / (hi->bytes - lo->bytes);
    SpeedTableValue t;
    t.value = lo->rate.value + slope * (bytes - lo->bytes);
    if (!finite_positive(t.value)) return unknown();
    t.counted_by = lo->rate.counted_by == TimeCountedBy::measurement &&
                           hi->rate.counted_by == TimeCountedBy::measurement
                       ? TimeCountedBy::measurement
                       : TimeCountedBy::physics_estimate;
    t.sample_count = lo->rate.sample_count + hi->rate.sample_count;
    t.scope = lo->rate.scope;
    t.interpolated = true;
    if (interpolated) *interpolated = true;
    return t;
  }
  return unknown();
}

SpeedTable SpeedTable::nominal_estimate(const HardwareSpecs& hw) {
  (void)hw;
  // Uniform rates live in HardwareSpecs directly; the scoped table carries
  // only version + samples. Nominal construction only stamps the version.
  SpeedTable s;
  s.version = 1;
  return s;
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
