// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 two-rule series bounds (2D offload): definitions. See series_bound.h.
#include "core/plan/series_bound.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace flyx::plan {
namespace {

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

bool series_matches_scope(const LogicalMeasurementSeries& ls, const interfaces::WorkStage& stage, WorkPhase phase,
                          const std::string& pkey, int layer_index, int cpu_threads, int query_rows,
                          int query_ctx_lo) {
  (void)pkey;
  (void)layer_index;
  (void)phase;  // observational only: a prefill point serves an identical decode stage
  if (ls.varies == MeasurementSeries::Varies::bytes) return false;
  // KernelScope: kernel + LayerDims (exact struct equality) + device +
  // precision + cpu_threads (CPU stages only; GPU kernels ignore threads).
  // placement_id, layer_index, timing_boundary/stage_id, and phase are NEVER
  // part of the scope key. Empty kernels never match.
  if (ls.kernel.empty() || stage.kernel.empty()) return false;
  const KernelScope series_scope{ls.kernel, ls.dims, ls.device, ls.precision, ls.cpu_threads};
  const KernelScope query_scope{stage.kernel, stage.dims, stage.device, stage.precision, cpu_threads};
  if (!(series_scope == query_scope)) return false;
  if (ls.varies == MeasurementSeries::Varies::rows) {
    if (ls.fixed_context_pos < 0 || ls.fixed_context_pos != query_ctx_lo) return false;
  } else {
    if (ls.fixed_rows <= 0 || ls.fixed_rows != query_rows) return false;
  }
  return true;
}

}  // namespace

// Binding work count w for a stage, strictly on its declared single work axis
// (one stage, one axis; NEVER switches between flops and bytes on a single series).
double stage_work(const interfaces::WorkStage& stage) {
  if (stage.device == interfaces::WorkStage::Device::pcie_h2d ||
      stage.device == interfaces::WorkStage::Device::pcie_d2h ||
      stage.device == interfaces::WorkStage::Device::disk ||
      stage.device == interfaces::WorkStage::Device::host_ram_stage) {
    return stage.bytes > 0 ? stage.bytes : 0.0;
  }
  switch (stage.work_axis) {
    case interfaces::WorkStage::WorkAxis::bytes: {
      if (stage.bytes > 0) return stage.bytes;
      if (!stage.cpu_items.empty()) {
        double item_bytes = 0.0;
        for (const auto& item : stage.cpu_items) {
          if (item.bytes > 0) item_bytes += item.bytes;
        }
        return item_bytes;
      }
      return 0.0;
    }
    case interfaces::WorkStage::WorkAxis::attention_work:
    case interfaces::WorkStage::WorkAxis::flops:
    default: {
      if (stage.flops > 0) return stage.flops;
      if (!stage.cpu_items.empty()) {
        double item_flops = 0.0;
        for (const auto& item : stage.cpu_items) {
          if (item.flops > 0) item_flops += item.flops;
        }
        return item_flops;
      }
      return 0.0;
    }
  }
}

bool is_measured_transfer_rate(const SpeedTableValue& v) {
  return v.counted_by == TimeCountedBy::measurement && finite_positive(v.value);
}

bool is_measured_fixed_cost(const SpeedTableValue& v) {
  return v.counted_by == TimeCountedBy::measurement && std::isfinite(v.value) && v.value >= 0;
}

double physical_min_transfer_ms(double bytes, const DiagnosticPeakRates& peaks) {
  if (!(bytes > 0) || !std::isfinite(bytes)) return 0.0;
  if (!finite_positive(peaks.pcie_bytes_per_ms)) return 0.0;
  const double floor = bytes / peaks.pcie_bytes_per_ms;
  return (std::isfinite(floor) && floor >= 0) ? floor : 0.0;
}

const char* device_name(interfaces::WorkStage::Device d) {
  using Device = interfaces::WorkStage::Device;
  switch (d) {
    case Device::gpu:
      return "gpu";
    case Device::cpu:
      return "cpu";
    case Device::pcie_h2d:
      return "pcie_h2d";
    case Device::pcie_d2h:
      return "pcie_d2h";
    case Device::disk:
      return "disk";
    case Device::host_ram_stage:
      return "host_ram_stage";
  }
  return "unknown";
}

const char* phase_name(WorkPhase p) {
  return p == WorkPhase::prefill ? "prefill" : "decode";
}

std::string dtype_name(flyx_dtype dt) {
  switch (dt) {
    case FLYX_DT_BF16:
      return "bf16";
    case FLYX_DT_F16:
      return "f16";
    case FLYX_DT_F32:
      return "f32";
    case FLYX_DT_F64:
      return "f64";
    case FLYX_DT_I32:
      return "i32";
    case FLYX_DT_U32:
      return "u32";
    case FLYX_DT_I64:
      return "i64";
    case FLYX_DT_U8:
      return "u8";
    case FLYX_DT_F8E4M3:
      return "f8e4m3";
    case FLYX_DT_NVFP4:
      return "nvfp4";
    case FLYX_DT_GGML_MXFP4:
      return "mxfp4";
    default:
      return "dtype(" + std::to_string(int(dt)) + ")";
  }
}

std::string fmt_scope_num(double v) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.6g", v);
  return buf;
}

// Emits a physics-floor diagnostic (compared_with = formula) for a transfer
// time below physical_min_transfer_ms. Diagnosis only; the caller refuses.
void emit_physical_min_diff(std::vector<MeasuredTimeDiff>* out, const std::string& scope, const std::string& cid,
                            std::optional<int> pass_pos, const std::string& stage_id, double floor_ms,
                            double measured_ms, int sample_count) {
  if (!out || !(floor_ms > 0) || !std::isfinite(measured_ms)) return;
  MeasuredTimeDiff d;
  d.compared_with = MeasuredTimeDiff::ComparedWith::formula;
  d.scope = scope;
  d.candidate_id = cid;
  d.pass_pos = pass_pos;
  d.stage_id = stage_id;
  d.formula_ms = floor_ms;
  d.measured_ms = measured_ms;
  d.ratio = floor_ms > 0 ? measured_ms / floor_ms : 0.0;
  d.sample_count = sample_count;
  d.has_enough_samples = sample_count >= 2;
  out->push_back(std::move(d));
}

// Resolves a transfer stage's exact observed size or two-rule monotonic
// upper bound from the ONE merged LogicalMeasurementSeries matching
// (device = transfer direction, host_memory_class = pinned/pageable).
// Where DiagnosticPeakRates carries a peak PCIe rate, any priced time below
// physical_min_transfer_ms is a broken measurement: it is refused
// (physical_violation = true) with a MeasuredTimeDiff(compared_with = formula).
TransferLookupResult resolve_transfer_work_bound(const std::vector<LogicalMeasurementSeries>& series_index,
                                                 interfaces::WorkStage::Device dev, HostMemoryClass mem_class,
                                                 double bytes, std::vector<MeasuredTimeDiff>* diffs_out,
                                                 const std::string& scope, const std::string& cid,
                                                 std::optional<int> pass_pos, const std::string& stage_id,
                                                 const DiagnosticPeakRates* peaks,
                                                 bool* physical_violation_out, bool build_basis) {
  TransferLookupResult out;
  if (physical_violation_out) *physical_violation_out = false;
  if (!(bytes > 0) || !std::isfinite(bytes)) return out;
  auto work_near = [](double a, double b) {
    return std::fabs(a - b) <= 1e-12 * std::max(1.0, b);
  };
  const double phys_floor = peaks ? physical_min_transfer_ms(bytes, *peaks) : 0.0;
  auto check_physical = [&](double ms, int sample_count) -> bool {
    if (phys_floor > 0 && ms < phys_floor - 1e-9) {
      emit_physical_min_diff(diffs_out, scope, cid, pass_pos, stage_id, phys_floor, ms, sample_count);
      out.physical_violation = true;
      if (physical_violation_out) *physical_violation_out = true;
      return false;
    }
    return true;
  };
  for (const auto& ls : series_index) {
    if (ls.varies != MeasurementSeries::Varies::bytes) continue;
    if (ls.device != dev) continue;
    if (dev != interfaces::WorkStage::Device::disk && ls.host_memory_class != mem_class) continue;
    if (ls.raw.empty()) continue;
    out.has_series = true;
    if (!ls.contradictions.empty()) out.contradicted = true;
    for (const auto& c : ls.contradictions) {
      emit_work_contradiction(diffs_out, scope, cid, pass_pos, stage_id, c.lo, c.hi, c.ratio);
    }
    // Exact healthy point (excluded points never serve, not even exactly).
    // Conservative price: max_ms. Authorization needs sample_count >= 2.
    double exact_ms = -1.0;
    int exact_count = 0;
    double exact_min = 0;
    for (size_t pi = 0; pi < ls.points.size(); ++pi) {
      const auto& p = ls.points[pi];
      if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
      if (work_near(p.bytes, bytes) && p.max_ms > exact_ms) {
        exact_ms = p.max_ms;
        exact_count = p.sample_count;
        exact_min = p.min_ms;
      }
    }
    if (exact_ms >= 0.0) {
      if (!check_physical(exact_ms, exact_count)) return out;
      out.found = true;
      out.is_bound = false;
      out.ms = exact_ms;
      out.noise_ms = std::max(0.0, exact_ms - exact_min);
      out.sample_count = exact_count;
      out.seg_w_lo = bytes;
      out.seg_w_hi = bytes;
      return out;
    }
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes, build_basis);
    if (b.ok) {
      if (!check_physical(b.bound_ms, b.sample_count)) return out;
      out.found = true;
      out.is_bound = true;
      out.ms = b.bound_ms;
      out.noise_ms = b.noise_ms;
      out.sample_count = b.sample_count;
      out.linear_interp_ms = b.linear_interp_ms;
      out.bound_from_samples = b.basis;
      out.seg_w_lo = b.seg_w_lo;
      out.seg_w_hi = b.seg_w_hi;
      return out;
    }
  }
  return out;
}

void emit_work_contradiction(std::vector<MeasuredTimeDiff>* out, const std::string& scope, const std::string& cid,
                             std::optional<int> pass_pos, const std::string& stage_id,
                             const MeasurementSeries::Point& lo, const MeasurementSeries::Point& hi, double ratio) {
  if (!out) return;
  for (const auto& existing : *out) {
    if (existing.compared_with == MeasuredTimeDiff::ComparedWith::narrower_pass && existing.scope == scope &&
        existing.candidate_id == cid && existing.pass_pos == pass_pos && existing.stage_id == stage_id &&
        std::fabs(existing.narrower_work - lo.work) <= 1e-12 * std::max(1.0, lo.work) &&
        std::fabs(existing.wider_work - hi.work) <= 1e-12 * std::max(1.0, hi.work)) {
      return;
    }
  }
  MeasuredTimeDiff d;
  d.compared_with = MeasuredTimeDiff::ComparedWith::narrower_pass;
  d.scope = scope;
  d.candidate_id = cid;
  d.pass_pos = pass_pos;
  d.stage_id = stage_id;
  d.measured_ms = hi.max_ms;
  d.ratio = ratio;
  d.spread_ms = hi.max_ms >= hi.min_ms ? hi.max_ms - hi.min_ms : 0.0;
  d.sample_count = std::min(lo.sample_count, hi.sample_count);
  d.has_enough_samples = (lo.sample_count >= 2 && hi.sample_count >= 2);
  d.narrower_rows = lo.rows;
  d.wider_rows = hi.rows;
  d.narrower_ms_per_row = lo.work > 0 ? lo.max_ms / lo.work : 0.0;
  d.wider_ms_per_row = hi.work > 0 ? hi.max_ms / hi.work : 0.0;
  d.narrower_work = lo.work;
  d.wider_work = hi.work;
  out->push_back(std::move(d));
}

// Resolves a stage's measured point or two-rule monotonic upper bound ONLY
// within the single merged LogicalMeasurementSeries whose fixed inputs
// (phase, device, precision, kernel, placement, timing_boundary, layer,
// cpu_threads, and fixed row count or fixed context_pos) match the stage and
// pass exactly. If ANY pair across identically-keyed MeasurementSeries entries
// breaks rule (a) or rule (b), the whole logical series yields NO inferred
// bounds (while exact observed points remain valid for exact execution, and
// MeasuredTimeDiff stays emitted).
WorkBoundResult resolve_stage_work_bound(const std::vector<LogicalMeasurementSeries>& series_index,
                                         const interfaces::WorkStage& stage, double w, WorkPhase phase,
                                         const std::string& pkey, int layer_index, int cpu_threads, int query_rows,
                                         int query_ctx_lo, int query_ctx_hi,
                                         std::vector<MeasuredTimeDiff>* diffs_out, const std::string& scope,
                                         const std::string& cid, std::optional<int> pass_pos, bool build_basis) {
  WorkBoundResult exact_res;
  WorkBoundResult bound_res;
  bool any_series = false;
  if (!(w > 0)) return {};
  auto work_near = [](double a, double b) {
    return std::fabs(a - b) <= 1e-12 * std::max(1.0, b);
  };
  for (const auto& ls : series_index) {
    if (!series_matches_scope(ls, stage, phase, pkey, layer_index, cpu_threads, query_rows, query_ctx_lo)) {
      continue;
    }
    if (ls.raw.empty()) continue;
    any_series = true;
    for (const auto& c : ls.contradictions) {
      emit_work_contradiction(diffs_out, scope, cid, pass_pos, stage.stage_id, c.lo, c.hi, c.ratio);
    }
    // Exact healthy point (excluded points never serve, not even exactly).
    // Conservative price: max_ms. Authorization needs sample_count >= 2.
    for (size_t pi = 0; pi < ls.points.size(); ++pi) {
      const auto& p = ls.points[pi];
      if (pi < ls.excluded.size() && ls.excluded[pi]) continue;
      const bool shape_exact = (ls.varies == MeasurementSeries::Varies::rows)
                                   ? (p.rows == query_rows && p.context_pos == query_ctx_lo)
                                   : (p.rows == query_rows && p.context_pos == query_ctx_lo &&
                                      (p.context_length <= 0 || p.context_length == query_ctx_lo ||
                                       p.context_length == query_ctx_hi));
      if (shape_exact && work_near(p.work, w)) {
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
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, w, build_basis);
    if (b.ok) {
      WorkBoundResult cand;
      cand.has_series = true;
      cand.found = true;
      cand.is_bound = true;
      cand.ms = b.bound_ms;
      cand.noise_ms = b.noise_ms;
      cand.work = w;
      cand.linear_interp_ms = b.linear_interp_ms;
      cand.bound_from_samples = b.basis;
      cand.sample_count = b.sample_count;
      cand.min_ms = b.min_ms;
      cand.max_ms = b.max_ms;
      cand.seg_w_lo = b.seg_w_lo;
      cand.seg_w_hi = b.seg_w_hi;
      cand.seg_tag = 2;
      if (!bound_res.found || cand.ms < bound_res.ms) {
        bound_res = std::move(cand);
      }
    }
  }
  if (exact_res.found) {
    exact_res.has_series = any_series;
    return exact_res;
  }
  if (bound_res.found) {
    bound_res.has_series = any_series;
    return bound_res;
  }
  WorkBoundResult none;
  none.has_series = any_series;
  return none;
}

}  // namespace flyx::plan
