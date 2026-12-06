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

TimeSource::TimeSource(const SpeedTable& speed, BatchKind kind) : speed_(&speed), kind_(kind) {
  index_ = filter_series_for_kind(speed, kind);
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

StageBound TimeSource::stage_ms(const KernelScope& scope, double axis, int query_rows,
                                int query_context_pos) const {
  StageBound out;
  if (!(axis > 0) || !std::isfinite(axis)) {
    out.missing = "unmeasured scope: non-positive or non-finite work axis (" + scope_text(scope, axis) + ")";
    return out;
  }
  // Thin lookup over the kind-filtered index, reusing the validated resolver:
  // a synthetic stage carries exactly the KernelScope (kernel/dims/device/
  // precision/threads) plus the work axis. Exact points price at max_ms;
  // between points the two-rule bound applies (sample_count >= 2 or refuse).
  interfaces::WorkStage stage;
  stage.stage_id = "scope:" + (scope.kernel.empty() ? std::string("<empty>") : scope.kernel);
  stage.device = scope.device;
  stage.precision = scope.precision;
  stage.kernel = scope.kernel;
  stage.bytes = axis;
  stage.flops = axis;
  stage.dims = scope.dims;
  const WorkBoundResult r = resolve_stage_work_bound(index_, stage, axis, WorkPhase::prefill, "", -1,
                                                     scope.cpu_threads, query_rows, query_context_pos,
                                                     query_context_pos, nullptr, "", "", std::nullopt);
  if (!r.found) {
    out.missing = "unmeasured scope: stage " + scope_text(scope, axis);
    return out;
  }
  out.ok = true;
  out.ms = r.ms;
  out.sample_count = r.sample_count;
  char buf[128];
  std::snprintf(buf, sizeof(buf), "%s", r.bound_from_samples.c_str());
  out.basis = buf;
  return out;
}

TransferBound TimeSource::pcie_transfer_ms(interfaces::WorkStage::Device direction, HostMemoryClass memory_class,
                                           double bytes) const {
  TransferBound out;
  using Device = interfaces::WorkStage::Device;
  if (direction != Device::pcie_h2d && direction != Device::pcie_d2h) {
    out.missing = "unmeasured scope: pcie_transfer_ms needs a PCIe direction (" +
                  transfer_text("pcie_transfer", direction, memory_class, bytes) + ")";
    return out;
  }
  if (!(bytes > 0) || !std::isfinite(bytes)) {
    if (bytes == 0) {
      out.ok = true;
      out.ms = 0;
      return out;
    }
    out.missing = "unmeasured scope: non-positive or non-finite transfer bytes (" +
                  transfer_text("pcie_transfer", direction, memory_class, bytes) + ")";
    return out;
  }
  const TransferLookupResult r = resolve_transfer_work_bound(index_, direction, memory_class, bytes, nullptr, "",
                                                             "", std::nullopt, "", nullptr);
  if (!r.found) {
    out.missing = "unmeasured scope: transfer " + transfer_text("pcie_transfer", direction, memory_class, bytes);
    return out;
  }
  out.ok = true;
  out.ms = r.ms;
  out.sample_count = r.sample_count;
  out.basis = r.bound_from_samples;
  return out;
}

TransferBound TimeSource::residency_change_ms(ResidencySeries::Direction direction, double bytes) const {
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
  // Exact reuse of the kernel/transfer two-rule evaluator (Fix-2 validated
  // index): exact healthy points price at max_ms, otherwise rule (a)/(b).
  const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(*ls, bytes);
  if (!b.ok) {
    out.missing = std::string("unmeasured scope: residency_change_ms ") + name +
                  " series has no boundable point for these bytes (need sample_count >= 2)";
    return out;
  }
  out.ok = true;
  out.ms = b.bound_ms;
  out.sample_count = b.sample_count;
  out.basis = b.basis;
  return out;
}

TransferBound TimeSource::graph_capture_ms() const {
  TransferBound out;
  if (!speed_ || !is_measured_fixed_cost(speed_->graph_capture_ms)) {
    out.missing = "unmeasured scope: fixed cost graph_capture_ms";
    return out;
  }
  out.ok = true;
  out.ms = speed_->graph_capture_ms.value;
  out.sample_count = speed_->graph_capture_ms.sample_count;
  out.basis = "measured fixed cost";
  return out;
}

}  // namespace flyx::plan
