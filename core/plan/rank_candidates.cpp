// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 dependency-ordered pricing: compute and VRAM-bound kernel stages take
// time ONLY from measured samples (exact match, whole-layer match, or
// two-rule work-axis bound), transfer stages take bytes / measured transfer
// rates + measured fixed costs, and unmeasured scopes refuse with their scope
// named. Peak hardware rates live separately in DiagnosticPeakRates for
// roofline diagnosis only and never affect ranking, gates, or authorization.
#include "core/plan/rank_candidates.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>

namespace flyx::plan {
namespace {

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

std::string order_name(interfaces::PrefillOrder o) {
  return o == interfaces::PrefillOrder::layer_by_layer ? "LBL" : "PBP";
}

std::string cold_name(interfaces::ColdExpertPath c) {
  switch (c) {
    case interfaces::ColdExpertPath::gpu_reads_ram:
      return "R";
    case interfaces::ColdExpertPath::gpu_and_cpu:
      return "B";
    case interfaces::ColdExpertPath::cpu:
      return "C";
  }
  return "?";
}

bool placement_equal(const Placement& a, const Placement& b) { return a == b; }

}  // namespace

std::string make_placement_id(const Placement& p) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/R%d/%s/%s/K%d/C%d/D%d/H%d/F%d", p.gpu_layers, p.gpu_experts_per_layer,
                p.rows_per_pass, order_name(p.order).c_str(), cold_name(p.cold_path).c_str(), p.gpu_kv_positions,
                p.cpu_attention_positions, p.device_positions, p.hosted_copies, p.kv_full_precision_rows);
  return buf;
}

std::string offload_candidate_name(const OffloadCandidate& p) { return p.candidate_id; }

double physical_min_transfer_ms(double bytes, const DiagnosticPeakRates& peaks) {
  if (!(bytes > 0) || !std::isfinite(bytes)) return 0.0;
  if (!finite_positive(peaks.pcie_bytes_per_ms)) return 0.0;
  const double floor = bytes / peaks.pcie_bytes_per_ms;
  return (std::isfinite(floor) && floor >= 0) ? floor : 0.0;
}

IssuedQuote::BoundPhaseBills IssuedQuote::summarize_decode(const PhaseQuote& decode) {
  BoundPhaseBills bills;
  bills.capacity_known = decode.capacity_known;
  bills.fits = decode.fits;
  bills.device_bytes = decode.device_bytes;
  bills.host_pinned_bytes = decode.host_pinned_bytes;
  bills.host_pageable_bytes = decode.host_pageable_bytes;
  bills.workspace_bytes = decode.workspace_bytes;
  bills.buffer_count = decode.buffer_count;
  bills.intervals.reserve(decode.decode_intervals.size());
  for (const auto& iv : decode.decode_intervals) {
    BoundDecodeInterval bi;
    bi.context_begin = iv.context_begin;
    bi.context_end = iv.context_end;
    bi.decode_rows = iv.decode_rows;
    bi.tokens_per_round = iv.tokens_per_round;
    bi.layer_count = iv.layers.size();
    for (const auto& lw : iv.layers) {
      bi.total_kv_writeback_bytes += lw.kv_writeback_bytes;
      bi.total_gpu_pcie_kv_bytes += lw.gpu_pcie_kv_bytes;
      bi.total_cpu_ram_kv_bytes += lw.cpu_ram_kv_bytes;
      for (const auto& st : lw.stages) {
        double st_bytes = st.bytes;
        double st_flops = st.flops;
        for (const auto& ci : st.cpu_items) {
          st_bytes += ci.bytes;
          st_flops += ci.flops;
        }
        bi.stages.push_back({lw.layer_index, st.device, st.precision,
                             st.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable, st_bytes,
                             st_flops});
      }
    }
    bills.intervals.push_back(std::move(bi));
  }
  return bills;
}

IssuedQuote QuoteIssuer::issue_quote(uint64_t epoch, std::string quote_id) {
  if (epoch == 0 || quote_id.empty()) return {};
  return IssuedQuote(epoch, std::move(quote_id), false, {}, {}, false, std::nullopt, 0, std::nullopt);
}

IssuedQuote QuoteIssuer::issue_replacement_quote(uint64_t epoch, std::string quote_id,
                                                 const Placement& prefill_placement, const PhaseQuote& new_decode,
                                                 const std::optional<PlacementChangeQuote>& new_edge,
                                                 int remaining_decode_tokens) {
  if (epoch == 0 || quote_id.empty() || remaining_decode_tokens <= 0) return {};
  if (!new_decode.capacity_known || !new_decode.fits) return {};
  if (new_decode.decode_intervals.empty()) return {};
  int span = 0;
  int expect = new_decode.decode_intervals.front().context_begin;
  for (const auto& iv : new_decode.decode_intervals) {
    if (iv.decode_rows <= 0 || !finite_positive(iv.tokens_per_round)) return {};
    if (iv.context_begin != expect || iv.context_end <= iv.context_begin) return {};
    if (iv.layers.empty()) return {};
    for (const auto& lw : iv.layers) {
      if (!lw.valid) return {};
    }
    span += iv.context_end - iv.context_begin;
    expect = iv.context_end;
  }
  if (span != remaining_decode_tokens) return {};
  const bool need_edge = !(new_decode.placement == prefill_placement);
  if (need_edge && !new_edge) return {};
  if (!need_edge && new_edge) return {};
  if (new_edge) {
    if (!new_edge->feasible || !new_edge->capacity_known) return {};
    if (!(new_edge->from_placement == prefill_placement)) return {};
    if (!(new_edge->to_placement == new_decode.placement)) return {};
  }
  return IssuedQuote(epoch, std::move(quote_id), true, make_placement_id(prefill_placement),
                     make_placement_id(new_decode.placement), new_edge.has_value(), new_edge,
                     remaining_decode_tokens, IssuedQuote::summarize_decode(new_decode));
}

bool IssuedQuote::matches_replacement(const Placement& prefill_placement, const PhaseQuote& new_decode,
                                      const std::optional<PlacementChangeQuote>& new_edge,
                                      int remaining_decode_tokens) const {
  if (!valid() || !is_replacement_) return false;
  if (bound_remaining_decode_tokens_ != remaining_decode_tokens) return false;
  if (bound_prefill_id_ != make_placement_id(prefill_placement)) return false;
  if (bound_decode_id_ != make_placement_id(new_decode.placement)) return false;
  if (has_bound_edge_ != new_edge.has_value()) return false;
  if (has_bound_edge_ && !(*bound_edge_ == *new_edge)) return false;
  if (!bound_decode_bills_ || !(*bound_decode_bills_ == summarize_decode(new_decode))) return false;
  return true;
}

std::optional<CandidateQuote> quote_decode_again_after_prefill(const CandidateQuote& old, PhaseQuote new_decode,
                                                           std::optional<PlacementChangeQuote> new_edge,
                                                           int remaining_decode_tokens,
                                                           IssuedQuote replacement_quote) {
  if (!replacement_quote.valid()) return std::nullopt;
  if (!(replacement_quote.epoch() > old.epoch) || replacement_quote.quote_id() == old.quote_id) return std::nullopt;
  if (remaining_decode_tokens <= 0) return std::nullopt;
  // Post-prefill replacement needs an actual L2-issued quote reference bound
  // to the new edge (prefill -> new decode placement) and the remaining decode
  // work: missing, unissued, wrong epoch, or mismatched edge/scope refuses.
  if (!new_decode.capacity_known || !new_decode.fits) return std::nullopt;
  const bool need_edge = !(new_decode.placement == old.prefill.placement);
  if (need_edge && !new_edge) return std::nullopt;
  if (!need_edge && new_edge) return std::nullopt;
  if (new_edge) {
    if (!new_edge->feasible || !new_edge->capacity_known) return std::nullopt;
    if (!(new_edge->from_placement == old.prefill.placement)) return std::nullopt;
    if (!(new_edge->to_placement == new_decode.placement)) return std::nullopt;
  }
  if (new_decode.decode_intervals.empty()) return std::nullopt;
  int span = 0;
  int expect = new_decode.decode_intervals.front().context_begin;
  for (const auto& iv : new_decode.decode_intervals) {
    if (iv.context_begin != expect || iv.context_end <= iv.context_begin) return std::nullopt;
    span += iv.context_end - iv.context_begin;
    expect = iv.context_end;
  }
  if (span != remaining_decode_tokens) return std::nullopt;
  if (!replacement_quote.matches_replacement(old.prefill.placement, new_decode, new_edge, remaining_decode_tokens)) {
    return std::nullopt;
  }
  CandidateQuote out = old;
  out.epoch = replacement_quote.epoch();
  out.quote_id = replacement_quote.quote_id();
  out.issued_quote = std::move(replacement_quote);
  out.decode = std::move(new_decode);
  out.prefill_to_decode = std::move(new_edge);
  // The old (epoch, quote_id) quote is never mutated in place: this returns a
  // new quote; the caller keeps the old one untouched and re-checks gates.
  return out;
}

namespace {

// One priced stage duration: the formula's, or a matched sample's.
struct StagePrice {
  bool ok = false;
  std::string fail;
  double ms = 0;
};

// Exact executable scope only: a flat MeasuredStageSample matches ONLY its
// single exact observed point (`observed_*` where specified on a declared
// range, else exact `min == max`). Beyond an exact observed point, ONLY a
// typed StageTimeBound derived from a MeasurementSeries can authorize.
bool sample_matches_scope(const MeasuredStageSample& s, int ctx_lo, int ctx_hi, int rows) {
  const bool rows_exact = s.observed_rows.has_value()
                              ? (*s.observed_rows == rows)
                              : (s.min_rows == rows && s.max_rows == rows);
  const bool ctx_exact = (s.observed_context_pos.has_value() && s.observed_context_end.has_value())
                             ? (*s.observed_context_pos == ctx_lo && *s.observed_context_end == ctx_hi)
                             : (s.min_context_pos == ctx_lo && s.max_context_pos == ctx_hi);
  return rows_exact && ctx_exact;
}

// Strict single-stage sample match: phase, device, precision, kernel,
// placement, a NON-EMPTY timing boundary naming exactly this stage, exact
// scope (or proven bound with basis), execution shape (threads, dtype,
// kernel), covered devices/kernels, and the exact layer. An empty timing
// boundary never matches anything; an empty kernel never matches anything
// (never a wildcard). Work-axis inference never runs across flat samples — it
// requires a typed MeasurementSeries.
const MeasuredStageSample* find_sample(const SpeedTable& speed, const interfaces::WorkStage& stage, WorkPhase phase,
                                       const std::string& pkey, int ctx_lo, int ctx_hi, int rows, int layer_index,
                                       int cpu_threads) {
  for (const auto& s : speed.measured_stage_ms) {
    if (s.phase != phase) continue;
    if (s.device != stage.device) continue;
    if (s.precision != stage.precision) continue;
    if (s.kernel.empty() || stage.kernel.empty()) continue;  // empty matches NOTHING
    if (s.kernel != stage.kernel) continue;
    if (s.placement_id != pkey) continue;
    if (s.timing_boundary.empty()) continue;  // never matches: refused
    if (s.timing_boundary != stage.stage_id) continue;
    if (!sample_matches_scope(s, ctx_lo, ctx_hi, rows)) continue;
    if (s.layer_index != layer_index) continue;
    // Execution shape: threads bind the elapsed time; a sample never reuses
    // across mismatched pools.
    if (s.cpu_threads != cpu_threads) continue;
    // Single-stage match only: the sample must declare exactly this stage.
    // Multi-stage or multi-layer samples never match a single stage.
    if (s.covered_stages.size() != 1 || s.covered_stages[0] != stage.stage_id) continue;
    // Covered devices/kernels bind the time where present.
    if (!s.covered_devices.empty()) {
      if (s.covered_devices.size() != 1 || s.covered_devices[0] != stage.device) continue;
    }
    if (!s.covered_kernels.empty()) {
      if (s.covered_kernels.size() != 1 || s.covered_kernels[0].empty() || s.covered_kernels[0] != stage.kernel)
        continue;
    }
    if (!std::isfinite(s.ms) || s.ms < 0) continue;
    return &s;
  }
  return nullptr;
}

// Binding work count w for a stage: FLOPs when the stage carries FLOPs (e.g.
// attention compute ~ r*(p + r/2), GEMM/FFN), else transfer/memory bytes.
double stage_work(const interfaces::WorkStage& stage) {
  if (stage.flops > 0) return stage.flops;
  if (!stage.cpu_items.empty()) {
    double item_flops = 0;
    double item_bytes = 0;
    for (const auto& item : stage.cpu_items) {
      if (item.flops > 0) item_flops += item.flops;
      if (item.bytes > 0) item_bytes += item.bytes;
    }
    if (item_flops > 0) return item_flops;
    if (stage.bytes > 0) return stage.bytes;
    return item_bytes;
  }
  return stage.bytes > 0 ? stage.bytes : 0.0;
}

bool series_matches_scope(const LogicalMeasurementSeries& ls, const interfaces::WorkStage& stage, WorkPhase phase,
                          const std::string& pkey, int layer_index, int cpu_threads, int query_rows,
                          int query_ctx_lo) {
  if (ls.varies == MeasurementSeries::Varies::bytes) return false;
  if (ls.phase != phase || ls.device != stage.device || ls.precision != stage.precision) return false;
  if (ls.kernel.empty() || stage.kernel.empty() || ls.kernel != stage.kernel) return false;
  if (ls.placement_id != pkey) return false;
  if (ls.timing_boundary.empty() || ls.timing_boundary != stage.stage_id) return false;
  if (ls.layer_index != layer_index || ls.cpu_threads != cpu_threads) return false;
  if (ls.varies == MeasurementSeries::Varies::rows) {
    if (ls.fixed_context_pos < 0 || ls.fixed_context_pos != query_ctx_lo) return false;
  } else {
    if (ls.fixed_rows <= 0 || ls.fixed_rows != query_rows) return false;
  }
  return true;
}

struct WorkBoundResult {
  bool has_series = false;
  bool series_broken = false;
  bool found = false;
  bool is_bound = false;
  double ms = 0;
  double work = 0;
  double linear_interp_ms = 0;
  std::string bound_from_samples;
  int sample_count = 0;
  double spread_ms = 0;
};

bool is_measured_transfer_rate(const SpeedTableValue& v) {
  return v.counted_by == TimeCountedBy::measurement && finite_positive(v.value);
}

bool is_measured_fixed_cost(const SpeedTableValue& v) {
  return v.counted_by == TimeCountedBy::measurement && std::isfinite(v.value) && v.value >= 0;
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

std::string unmeasured_scope_reason(const interfaces::WorkStage& st, int layer, WorkPhase phase,
                                    const std::string& pkey, int cpu_threads, const char* detail = nullptr) {
  std::string msg = "unmeasured scope: stage=" + st.stage_id + ", layer=" + std::to_string(layer) +
                    ", device=" + device_name(st.device) + ", precision=" + dtype_name(st.precision) +
                    ", kernel=" + (st.kernel.empty() ? "<empty>" : st.kernel) +
                    ", cpu_threads=" + std::to_string(cpu_threads) + ", phase=" + phase_name(phase) +
                    ", placement=" + pkey;
  if (detail && *detail) {
    msg += " (";
    msg += detail;
    msg += ")";
  }
  return msg;
}

struct TransferLookupResult {
  bool has_series = false;
  bool series_broken = false;
  bool found = false;
  bool is_bound = false;
  double ms = 0;
  double linear_interp_ms = 0;
  std::string bound_from_samples;
  bool physical_violation = false;  // priced/bound time below physical_min_transfer_ms
};

void emit_work_contradiction(std::vector<MeasuredTimeDiff>* out, const std::string& scope, const std::string& cid,
                             std::optional<int> pass_pos, const std::string& stage_id,
                             const MeasurementSeries::Point& lo, const MeasurementSeries::Point& hi, double ratio);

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
// (device = transfer direction, host_memory_class = pinned/pageable, link_id).
// Where DiagnosticPeakRates carries a peak PCIe rate, any priced time below
// physical_min_transfer_ms is a broken measurement: it is refused
// (physical_violation = true) with a MeasuredTimeDiff(compared_with = formula).
TransferLookupResult resolve_transfer_work_bound(const std::vector<LogicalMeasurementSeries>& series_index,
                                                 interfaces::WorkStage::Device dev, HostMemoryClass mem_class,
                                                 double bytes, std::vector<MeasuredTimeDiff>* diffs_out,
                                                 const std::string& scope, const std::string& cid,
                                                 std::optional<int> pass_pos, const std::string& stage_id,
                                                 const DiagnosticPeakRates* peaks = nullptr,
                                                 bool* physical_violation_out = nullptr) {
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
    if (!ls.link_id.empty()) continue;
    if (dev != interfaces::WorkStage::Device::disk && ls.host_memory_class != mem_class) continue;
    if (ls.raw.empty()) continue;
    out.has_series = true;
    if (ls.broken) out.series_broken = true;
    for (const auto& c : ls.contradictions) {
      emit_work_contradiction(diffs_out, scope, cid, pass_pos, stage_id, c.lo, c.hi, c.ratio);
    }
    double exact_ms = -1.0;
    int exact_count = 0;
    for (const auto& p : ls.raw) {
      if (work_near(p.bytes, bytes) && p.ms > exact_ms) {
        exact_ms = p.ms;
        exact_count = p.sample_count;
      }
    }
    if (exact_ms >= 0.0) {
      if (!check_physical(exact_ms, exact_count)) return out;
      out.found = true;
      out.is_bound = false;
      out.ms = exact_ms;
      return out;
    }
    if (ls.broken) return out;  // whole broken transfer series gives NO inferred bounds
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes);
    if (b.ok) {
      if (!check_physical(b.bound_ms, b.sample_count)) return out;
      out.found = true;
      out.is_bound = true;
      out.ms = b.bound_ms;
      out.linear_interp_ms = b.linear_interp_ms;
      out.bound_from_samples = b.basis;
      return out;
    }
  }
  return out;
}

// Transfer stage pricing ONLY from measured transfer MeasurementSeries
// (Varies::bytes, including PcieRates points, scoped by direction and host
// memory class) or measured disk / shared RAM rates, plus measured fixed costs.
// Non-exact transfer sizes use the two-rule conservative bound (never tagged as
// exact "measured"). Unmeasured or contradicted rate/series refuses with scope
// named.
std::optional<double> price_transfer_stage(const interfaces::WorkStage& stage, const SpeedTable& speed,
                                           const std::vector<LogicalMeasurementSeries>& series_index, int layer,
                                           WorkPhase phase, std::string* fail,
                                           TransferLookupResult* transfer_bound_out = nullptr,
                                           std::vector<MeasuredTimeDiff>* diffs_out = nullptr,
                                           const std::string* scope = nullptr, const std::string* cid = nullptr,
                                           std::optional<int> pass_pos = std::nullopt,
                                           const DiagnosticPeakRates* peaks = nullptr) {
  using Device = interfaces::WorkStage::Device;
  const double bytes = stage.bytes;
  if (transfer_bound_out) *transfer_bound_out = {};
  if (bytes < 0 || !std::isfinite(bytes)) {
    if (fail) {
      *fail = "unmeasured scope: transfer stage has non-finite bytes (stage=" + stage.stage_id +
              ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase) + ")";
    }
    return std::nullopt;
  }
  double ms = 0;
  const std::string diff_scope = scope ? *scope : phase_name(phase);
  const std::string diff_cid = cid ? *cid : "";
  const HostMemoryClass mem_class = stage.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  switch (stage.device) {
    case Device::pcie_h2d:
    case Device::pcie_d2h: {
      if (bytes > 0) {
        const bool h2d = (stage.device == Device::pcie_h2d);
        bool phys_violation = false;
        const TransferLookupResult tb =
            resolve_transfer_work_bound(series_index, stage.device, mem_class, bytes, diffs_out, diff_scope, diff_cid,
                                        pass_pos, stage.stage_id, peaks, &phys_violation);
        if (phys_violation) {
          if (fail) {
            *fail = "physics contradiction: measured transfer faster than physical minimum (stage " +
                    stage.stage_id + ", layer " + std::to_string(layer) + ")";
          }
          return std::nullopt;
        }
        if (!tb.found) {
          if (fail) {
            *fail = std::string("unmeasured scope: transfer ") + (h2d ? "pcie_h2d" : "pcie_d2h") + " (" +
                    (stage.pinned_host ? "pinned" : "pageable") + ", bytes=" + fmt_scope_num(bytes) +
                    "), stage=" + stage.stage_id + ", layer=" + std::to_string(layer) +
                    ", phase=" + phase_name(phase) +
                    (tb.series_broken ? " (MeasurementSeries invalidated by rule (a)/(b) contradiction)" : "");
          }
          return std::nullopt;
        }
        if (transfer_bound_out) *transfer_bound_out = tb;
        ms += tb.ms;
        if (stage.needs_copy_start) {
          if (!is_measured_fixed_cost(speed.copy_start_ms)) {
            if (fail) {
              *fail = "unmeasured scope: fixed cost copy_start_ms, stage=" + stage.stage_id +
                      ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase);
            }
            return std::nullopt;
          }
          ms += speed.copy_start_ms.value;
        }
      }
      break;
    }
    case Device::disk: {
      if (bytes > 0) {
        const TransferLookupResult tb =
            resolve_transfer_work_bound(series_index, Device::disk, HostMemoryClass::pinned, bytes, diffs_out,
                                        diff_scope, diff_cid, pass_pos, stage.stage_id);
        if (tb.found) {
          if (transfer_bound_out) *transfer_bound_out = tb;
          ms += tb.ms;
        } else if (tb.series_broken) {
          if (fail) {
            *fail = "unmeasured scope: transfer disk (bytes=" + fmt_scope_num(bytes) + "), stage=" + stage.stage_id +
                    ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase) +
                    " (MeasurementSeries invalidated by rule (a)/(b) contradiction)";
          }
          return std::nullopt;
        } else if (is_measured_transfer_rate(speed.disk_read_bytes_per_ms)) {
          ms += bytes / speed.disk_read_bytes_per_ms.value;
        } else {
          if (fail) {
            *fail = "unmeasured scope: transfer disk (disk_read_bytes_per_ms), stage=" + stage.stage_id +
                    ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase);
          }
          return std::nullopt;
        }
      }
      break;
    }
    case Device::host_ram_stage: {
      if (bytes > 0) {
        const TransferLookupResult tb =
            resolve_transfer_work_bound(series_index, Device::host_ram_stage, mem_class, bytes, diffs_out,
                                        diff_scope, diff_cid, pass_pos, stage.stage_id);
        if (tb.found) {
          if (transfer_bound_out) *transfer_bound_out = tb;
          ms += tb.ms;
        } else if (tb.series_broken) {
          if (fail) {
            *fail = "unmeasured scope: transfer host_ram_stage (" +
                    std::string(stage.pinned_host ? "pinned" : "pageable") + ", bytes=" + fmt_scope_num(bytes) +
                    "), stage=" + stage.stage_id + ", layer=" + std::to_string(layer) +
                    ", phase=" + phase_name(phase) +
                    " (MeasurementSeries invalidated by rule (a)/(b) contradiction)";
          }
          return std::nullopt;
        } else if (is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
          ms += bytes / speed.shared_ram_bytes_per_ms.value;
        } else {
          if (fail) {
            *fail = "unmeasured scope: transfer host_ram_stage (shared_ram_bytes_per_ms), stage=" + stage.stage_id +
                    ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase);
          }
          return std::nullopt;
        }
      }
      break;
    }
    case Device::gpu:
    case Device::cpu:
      return std::nullopt;
  }
  if (stage.needs_sync) {
    if (!is_measured_fixed_cost(speed.sync_ms)) {
      if (fail) {
        *fail = "unmeasured scope: fixed cost sync_ms, stage=" + stage.stage_id +
                ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase);
      }
      return std::nullopt;
    }
    ms += speed.sync_ms.value;
  }
  if (!std::isfinite(ms) || ms < 0) {
    if (fail) *fail = "transfer stage price is non-finite (stage=" + stage.stage_id + ")";
    return std::nullopt;
  }
  return ms;
}

// Measured transfer bus floor for a single transfer stage (without failing when
// fixed copy_start_ms or sync_ms are unmeasured).
double transfer_bus_floor_ms(const interfaces::WorkStage& stage, const SpeedTable& speed,
                             const std::vector<LogicalMeasurementSeries>& series_index) {
  using Device = interfaces::WorkStage::Device;
  const double bytes = stage.bytes;
  if (!(bytes >= 0) || !std::isfinite(bytes)) return 0.0;
  double floor = 0.0;
  const HostMemoryClass mem_class = stage.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  switch (stage.device) {
    case Device::pcie_h2d:
    case Device::pcie_d2h: {
      if (bytes > 0) {
        const TransferLookupResult tb =
            resolve_transfer_work_bound(series_index, stage.device, mem_class, bytes, nullptr, "", "", std::nullopt,
                                        stage.stage_id);
        if (!tb.found) return 0.0;
        floor += tb.ms;
        if (stage.needs_copy_start && is_measured_fixed_cost(speed.copy_start_ms)) {
          floor += speed.copy_start_ms.value;
        }
      }
      break;
    }
    case Device::disk: {
      if (bytes > 0) {
        const TransferLookupResult tb =
            resolve_transfer_work_bound(series_index, Device::disk, HostMemoryClass::pinned, bytes, nullptr, "", "",
                                        std::nullopt, stage.stage_id);
        if (tb.found) {
          floor += tb.ms;
        } else if (is_measured_transfer_rate(speed.disk_read_bytes_per_ms)) {
          floor += bytes / speed.disk_read_bytes_per_ms.value;
        } else {
          return 0.0;
        }
      }
      break;
    }
    case Device::host_ram_stage: {
      if (bytes > 0) {
        const TransferLookupResult tb =
            resolve_transfer_work_bound(series_index, Device::host_ram_stage, mem_class, bytes, nullptr, "", "",
                                        std::nullopt, stage.stage_id);
        if (tb.found) {
          floor += tb.ms;
        } else if (is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
          floor += bytes / speed.shared_ram_bytes_per_ms.value;
        } else {
          return 0.0;
        }
      }
      break;
    }
    case Device::gpu:
    case Device::cpu:
      return 0.0;
  }
  if (stage.needs_sync && is_measured_fixed_cost(speed.sync_ms)) floor += speed.sync_ms.value;
  return (std::isfinite(floor) && floor >= 0) ? floor : 0.0;
}

// Strictly diagnostic-only hardware roofline time for MeasuredTimeDiff
// (compared_with = formula). NEVER used for ranking, gates, authorization, or
// vetoing a stage.
std::optional<double> stage_roofline_ms(const interfaces::WorkStage& stage, const DiagnosticPeakRates* peaks,
                                        const SpeedTable& speed,
                                        const std::vector<LogicalMeasurementSeries>& series_index, int cpu_threads) {
  using Device = interfaces::WorkStage::Device;
  const double bytes = stage.bytes;
  const double flops = stage.flops;
  double ms = 0;
  switch (stage.device) {
    case Device::gpu: {
      if (!peaks) return std::nullopt;
      if (bytes > 0) {
        if (!finite_positive(peaks->vram_bytes_per_ms)) return std::nullopt;
        ms = std::max(ms, bytes / peaks->vram_bytes_per_ms);
      } else if (bytes < 0 || !std::isfinite(bytes)) {
        return std::nullopt;
      }
      if (flops > 0) {
        if (stage.precision != peaks->gpu_flops_dtype || !finite_positive(peaks->gpu_flops_per_ms)) {
          return std::nullopt;
        }
        ms = std::max(ms, flops / peaks->gpu_flops_per_ms);
      } else if (flops < 0 || !std::isfinite(flops)) {
        return std::nullopt;
      }
      if (stage.needs_sync && is_measured_fixed_cost(speed.sync_ms)) ms += speed.sync_ms.value;
      return (std::isfinite(ms) && ms >= 0) ? std::optional<double>(ms) : std::nullopt;
    }
    case Device::cpu: {
      if (!peaks) return std::nullopt;
      const double ram_bw = finite_positive(peaks->ram_bytes_per_ms)
                                ? peaks->ram_bytes_per_ms
                                : (is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)
                                       ? speed.shared_ram_bytes_per_ms.value
                                       : 0.0);
      if (!stage.cpu_items.empty()) {
        const int threads = std::max(1, cpu_threads);
        double sum = 0, worst = 0;
        for (const auto& item : stage.cpu_items) {
          double item_ms = 0;
          if (item.bytes > 0) {
            if (!finite_positive(ram_bw)) return std::nullopt;
            item_ms = std::max(item_ms, item.bytes / ram_bw);
          }
          if (item.flops > 0) {
            if (item.precision != peaks->cpu_flops_dtype || !finite_positive(peaks->cpu_flops_per_ms)) {
              return std::nullopt;
            }
            item_ms = std::max(item_ms, item.flops / peaks->cpu_flops_per_ms);
          }
          if (!(item.bytes >= 0) || !(item.flops >= 0)) return std::nullopt;
          sum += item_ms;
          worst = std::max(worst, item_ms);
        }
        ms = std::max(worst, sum / double(threads));
      } else {
        if (bytes > 0) {
          if (!finite_positive(ram_bw)) return std::nullopt;
          ms = std::max(ms, bytes / ram_bw);
        }
        if (flops > 0) {
          if (stage.precision != peaks->cpu_flops_dtype || !finite_positive(peaks->cpu_flops_per_ms)) {
            return std::nullopt;
          }
          ms = std::max(ms, flops / (peaks->cpu_flops_per_ms * double(std::max(1, cpu_threads))));
        }
      }
      if (stage.needs_sync && is_measured_fixed_cost(speed.sync_ms)) ms += speed.sync_ms.value;
      return (std::isfinite(ms) && ms >= 0) ? std::optional<double>(ms) : std::nullopt;
    }
    case Device::pcie_h2d:
    case Device::pcie_d2h:
    case Device::disk:
    case Device::host_ram_stage:
      return price_transfer_stage(stage, speed, series_index, -1, WorkPhase::prefill, nullptr);
  }
  return std::nullopt;
}

struct PhasePrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool all_proven = true;  // every stage priced by a matched sample or a proven bound
  std::vector<OffloadCandidate::StageTimeBound> stage_time_bounds;
};

// One schedulable item: a stage of one layer's chunk.
struct Item {
  int layer = 0;
  int chunk = 0;  // pass/interval index; -1 for once-per-layer upload groups
  int stage_idx = 0;
  const interfaces::WorkStage* stage = nullptr;
  int ctx_lo = 0;
  int ctx_hi = 0;
  int chunk_rows = 0;
  int seq = 0;  // expansion order: deterministic topological tie-break
};

// Overflow-free item key: layer, chunk (upload groups are -1), stage index.
struct ItemKey {
  int layer = 0;
  int chunk = 0;
  int stage_idx = 0;
  bool operator==(const ItemKey&) const = default;
};

bool is_upload_group_stage(const interfaces::WorkStage& s) {
  return s.is_weight_upload_group;
}

bool is_kv_visible_attn(const interfaces::WorkStage& s) {
  return s.reads_prior_pass_kv;
}

// Every physical resource a stage's device actually uses. GPU compute uses
// the GPU timeline only; everything touching host RAM also uses it.
bool stage_uses_ram(interfaces::WorkStage::Device d) {
  using Device = interfaces::WorkStage::Device;
  return d == Device::cpu || d == Device::pcie_h2d || d == Device::pcie_d2h || d == Device::disk ||
         d == Device::host_ram_stage;
}

// One chunk's scoped work: its context span, rows, and per-layer LayerWork.
struct ChunkView {
  int ctx_lo = 0;
  int ctx_hi = 0;
  int rows = 0;
  const std::vector<interfaces::LayerWork>* layers = nullptr;  // per-layer work for THIS chunk
  int chunk = 0;
};

// Committed host-RAM usage interval for numeric bandwidth sharing.
struct RamInterval {
  double start = 0;
  double end = 0;
  double rate = 0;  // bytes/ms demanded over [start, end)
};

bool is_measured_time_diff(double formula_ms, double measured_ms, int sample_count, double spread_ms) {
  if (!(formula_ms > 0) || !(measured_ms > 0)) return false;
  if (sample_count < 2) return true;  // emits ratio-only entry with has_enough_samples = false
  const double spread = spread_ms > 0 ? spread_ms : 0;
  return std::fabs(measured_ms - formula_ms) > spread;
}

// Emits a formula-vs-measurement diagnostic with the measured spread as the
// bound. With < 2 samples there is no bound (has_enough_samples = false): only
// the ratio is reported. With >= 2 samples outside the spread an entry with
// has_enough_samples = true is emitted; inside the spread nothing is emitted.
// Never changes ranking.
void emit_measured_time_diff(std::vector<MeasuredTimeDiff>* out, const std::string& scope,
                             const std::string& cid, std::optional<int> pos, const std::string& stage,
                             double formula_ms, double measured_ms, int sample_count, double spread_ms) {
  if (!out || !is_measured_time_diff(formula_ms, measured_ms, sample_count, spread_ms)) return;
  MeasuredTimeDiff d;
  d.compared_with = MeasuredTimeDiff::ComparedWith::formula;
  d.scope = scope;
  d.candidate_id = cid;
  d.pass_pos = pos;
  d.stage_id = stage;
  d.formula_ms = formula_ms;
  d.measured_ms = measured_ms;
  d.ratio = measured_ms / formula_ms;
  d.spread_ms = spread_ms;
  d.sample_count = sample_count;
  d.has_enough_samples = sample_count >= 2;
  out->push_back(std::move(d));
}

// Compares two exact-row measured samples of the same stage and layer at
// different row counts. Records MeasuredTimeDiff (compared_with =
// narrower_pass) when the wider pass is slower per row than the narrower pass
// beyond their combined measured spread, requiring sample_count >= 2 on both
// so the spread can judge. Diagnosis only: never changes candidate order,
// excludes, or narrows pass width.
void check_narrower_pass_diffs(std::vector<MeasuredTimeDiff>* out, const SpeedTable& speed,
                           const MeasuredStageSample& sample, const std::string& scope,
                           const std::string& cid, std::optional<int> pass_pos, const std::string& stage_label) {
  if (!out) return;
  if (sample.min_rows <= 0 || sample.min_rows != sample.max_rows) return;
  if (sample.sample_count < 2 || !finite_positive(sample.ms)) return;
  if (sample.kernel.empty() || sample.timing_boundary.empty()) return;
  for (const auto& other : speed.measured_stage_ms) {
    if (&other == &sample) continue;
    if (other.min_rows <= 0 || other.min_rows != other.max_rows) continue;
    if (other.min_rows == sample.min_rows) continue;
    if (other.sample_count < 2 || !finite_positive(other.ms)) continue;
    if (other.phase != sample.phase || other.placement_id != sample.placement_id || other.device != sample.device ||
        other.precision != sample.precision || other.kernel != sample.kernel ||
        other.timing_boundary != sample.timing_boundary || other.layer_index != sample.layer_index ||
        other.cpu_threads != sample.cpu_threads || other.min_context_pos != sample.min_context_pos ||
        other.covered_stages != sample.covered_stages || other.covered_devices != sample.covered_devices ||
        other.covered_kernels != sample.covered_kernels) {
      continue;
    }
    const MeasuredStageSample* narrower = sample.min_rows < other.min_rows ? &sample : &other;
    const MeasuredStageSample* wider_s = sample.min_rows < other.min_rows ? &other : &sample;
    const int n_rows = narrower->min_rows;
    const int w_rows = wider_s->min_rows;
    const double n_per_row = narrower->ms / double(n_rows);
    const double w_per_row = wider_s->ms / double(w_rows);
    const double n_spread = (narrower->spread_ms > 0 ? narrower->spread_ms : 0.0) / double(n_rows);
    const double w_spread = (wider_s->spread_ms > 0 ? wider_s->spread_ms : 0.0) / double(w_rows);
    if (!(w_per_row - n_per_row > n_spread + w_spread)) continue;
    bool dup = false;
    for (const auto& existing : *out) {
      if (existing.compared_with == MeasuredTimeDiff::ComparedWith::narrower_pass &&
          existing.scope == scope && existing.candidate_id == cid && existing.pass_pos == pass_pos &&
          existing.stage_id == stage_label && existing.narrower_rows == n_rows && existing.wider_rows == w_rows) {
        dup = true;
        break;
      }
    }
    if (dup) continue;
    MeasuredTimeDiff d;
    d.compared_with = MeasuredTimeDiff::ComparedWith::narrower_pass;
    d.scope = scope;
    d.candidate_id = cid;
    d.pass_pos = pass_pos;
    d.stage_id = stage_label;
    d.measured_ms = wider_s->ms;
    d.ratio = n_per_row > 0 ? w_per_row / n_per_row : 0.0;
    d.spread_ms = (wider_s->spread_ms > 0 ? wider_s->spread_ms : 0.0);
    d.sample_count = std::min(narrower->sample_count, wider_s->sample_count);
    d.has_enough_samples = true;
    d.narrower_rows = n_rows;
    d.wider_rows = w_rows;
    d.narrower_ms_per_row = n_per_row;
    d.wider_ms_per_row = w_per_row;
    out->push_back(std::move(d));
  }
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
  d.measured_ms = hi.ms;
  d.ratio = ratio;
  d.spread_ms = hi.spread_ms > 0 ? hi.spread_ms : 0.0;
  d.sample_count = std::min(lo.sample_count, hi.sample_count);
  d.has_enough_samples = (lo.sample_count >= 2 && hi.sample_count >= 2);
  d.narrower_rows = lo.rows;
  d.wider_rows = hi.rows;
  d.narrower_ms_per_row = lo.work > 0 ? lo.ms / lo.work : 0.0;
  d.wider_ms_per_row = hi.work > 0 ? hi.ms / hi.work : 0.0;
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
                                         const std::string& cid, std::optional<int> pass_pos) {
  WorkBoundResult exact_res;
  WorkBoundResult bound_res;
  bool any_series = false;
  bool any_broken = false;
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
    if (ls.broken) any_broken = true;
    for (const auto& c : ls.contradictions) {
      emit_work_contradiction(diffs_out, scope, cid, pass_pos, stage.stage_id, c.lo, c.hi, c.ratio);
    }
    // Exact observed point in this series stays usable for its exact execution
    // even when other points in the series break monotonicity/amortization.
    for (const auto& p : ls.raw) {
      const bool shape_exact = (ls.varies == MeasurementSeries::Varies::rows)
                                   ? (p.rows == query_rows && p.context_pos == query_ctx_lo)
                                   : (p.rows == query_rows && p.context_pos == query_ctx_lo &&
                                      (p.context_length <= 0 || p.context_length == query_ctx_lo ||
                                       p.context_length == query_ctx_hi));
      if (shape_exact && work_near(p.work, w)) {
        if (!exact_res.found || p.ms > exact_res.ms) {
          exact_res.has_series = true;
          exact_res.series_broken = ls.broken;
          exact_res.found = true;
          exact_res.is_bound = false;
          exact_res.ms = p.ms;
          exact_res.work = p.work;
          exact_res.sample_count = p.sample_count;
          exact_res.spread_ms = p.spread_ms;
        }
      }
    }
    if (ls.broken) continue;  // whole broken series gives NO inferred bounds
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, w);
    if (b.ok) {
      WorkBoundResult cand;
      cand.has_series = true;
      cand.found = true;
      cand.is_bound = true;
      cand.ms = b.bound_ms;
      cand.work = w;
      cand.linear_interp_ms = b.linear_interp_ms;
      cand.bound_from_samples = b.basis;
      cand.sample_count = b.sample_count;
      cand.spread_ms = b.spread_ms;
      if (!bound_res.found || cand.ms < bound_res.ms) {
        bound_res = std::move(cand);
      }
    }
  }
  if (exact_res.found) {
    exact_res.has_series = any_series;
    exact_res.series_broken = any_broken;
    return exact_res;
  }
  if (bound_res.found) {
    bound_res.has_series = any_series;
    bound_res.series_broken = any_broken;
    return bound_res;
  }
  WorkBoundResult none;
  none.has_series = any_series;
  none.series_broken = any_broken;
  return none;
}

struct ScheduleResult {
  bool ok = false;
  std::string fail;
  double ms = 0;
};

struct Scheduler {
  const SpeedTable* speed = nullptr;
  const std::vector<LogicalMeasurementSeries>* series_index = nullptr;
  const DiagnosticPeakRates* peaks = nullptr;
  const std::string* candidate_id = nullptr;
  const std::string* scope = nullptr;
  WorkPhase phase = WorkPhase::prefill;
  std::string pkey;
  int cpu_threads = 1;
  int total_rows = 0;  // whole-phase rows (upload-group sample matching)
  int phase_ctx = 0;   // whole-phase first context position
  bool vertical = false;
  int last_chunk = 0;
  std::vector<MeasuredTimeDiff>* measured_time_diffs = nullptr;
  bool ram_shared = true;  // unknown concurrent rate: one shared host-RAM timeline
  double ram_bandwidth = 0;  // numeric B_conc > 0 where known

  double t_gpu = 0, t_h2d = 0, t_d2h = 0, t_disk = 0, t_host = 0, t_cpu = 0, t_ram = 0;
  std::vector<double> slot_free;
  std::vector<RamInterval> ram_used;
  std::vector<OffloadCandidate::StageTimeBound> stage_time_bounds;

  // One whole-layer replacement: the matched sample and its member nodes.
  struct WholeMatch {
    const MeasuredStageSample* sample = nullptr;
    std::vector<int> nodes;  // member item indices
    bool scheduled = false;
  };
  std::vector<WholeMatch> blocks;
  std::vector<int> node_block;  // node -> block index (-1: none)

  double resource_now(interfaces::WorkStage::Device d) {
    using Device = interfaces::WorkStage::Device;
    if (ram_shared && stage_uses_ram(d)) return t_ram;
    switch (d) {
      case Device::gpu:
        return t_gpu;
      case Device::cpu:
        return t_cpu;
      case Device::pcie_h2d:
        return t_h2d;
      case Device::pcie_d2h:
        return t_d2h;
      case Device::disk:
        return t_disk;
      case Device::host_ram_stage:
        return t_host;
    }
    return 0;
  }
  void resource_advance(interfaces::WorkStage::Device d, double t) {
    using Device = interfaces::WorkStage::Device;
    if (ram_shared && stage_uses_ram(d)) {
      t_ram = t;
      return;
    }
    switch (d) {
      case Device::gpu:
        t_gpu = t;
        break;
      case Device::cpu:
        t_cpu = t;
        break;
      case Device::pcie_h2d:
        t_h2d = t;
        break;
      case Device::pcie_d2h:
        t_d2h = t;
        break;
      case Device::disk:
        t_disk = t;
        break;
      case Device::host_ram_stage:
        t_host = t;
        break;
    }
  }

  // RAM a stage draws: CPU stages with parallel items bill their items'
  // bytes (a zero-byte aggregate with items still draws host RAM).
  static double stage_ram_bytes(const interfaces::WorkStage& st) {
    if (st.device == interfaces::WorkStage::Device::cpu && !st.cpu_items.empty() && !(st.bytes > 0)) {
      double t = 0;
      for (const auto& item : st.cpu_items) t += item.bytes;
      return t;
    }
    return st.bytes;
  }

  // Event-driven host-RAM bandwidth sharing with available-bandwidth
  // reservation: at time cur, committed active intervals already use `used`;
  // the stage progresses at its full rate where nothing is used, else at its
  // share of what is left. Monotone decreasing in B_conc; full overlap where
  // B_conc covers the combined demand; serialized where it is saturated or
  // unknown. Concurrent stages NEVER beat the physical bus limit
  // (total_ram_bytes / shared_ram_bytes_per_ms).
  double ram_commit(double t0, double ram_bytes, double dur_nominal) {
    if (ram_bytes <= 0) return t0;
    if (!(dur_nominal > 0)) {
      // Zero-duration move of real bytes: serialize behind committed RAM.
      double t = t0;
      for (const auto& iv : ram_used) t = std::max(t, iv.end);
      return t;
    }
    const double rho = ram_bytes / dur_nominal;
    double cur = t0;
    double remaining = ram_bytes;
    for (int iter = 0; iter < 8 * int(ram_used.size()) + 16 && remaining > 1e-9; ++iter) {
      double used = 0;
      double next_event = std::numeric_limits<double>::infinity();
      for (const auto& iv : ram_used) {
        if (iv.end <= cur) continue;
        if (iv.start <= cur) {
          used += iv.rate;
          next_event = std::min(next_event, iv.end);
        } else {
          next_event = std::min(next_event, iv.start);
        }
      }
      // Available-bandwidth reservation: no stage ever exceeds what the bus
      // has left, including the first one (used == 0 still caps at B_conc).
      const double effective = std::min(rho, std::max(0.0, ram_bandwidth - used));
      if (!(effective > 0)) {
        if (next_event < std::numeric_limits<double>::infinity()) {
          cur = next_event;
          continue;
        }
        double t = cur;
        for (const auto& iv : ram_used) t = std::max(t, iv.end);
        cur = t;
        continue;
      }
      const double dt_need = remaining / effective;
      double dt = dt_need;
      if (next_event < std::numeric_limits<double>::infinity()) dt = std::min(dt, std::max(0.0, next_event - cur));
      if (!(dt > 0)) dt = dt_need;
      const double seg_end = cur + dt;
      ram_used.push_back({cur, seg_end, effective});
      remaining -= effective * dt;
      cur = seg_end;
    }
    return cur;
  }

  // Buffer slot key: vertical streaming holds one upload for all chunks.
  int buffer_key(int chunk) const { return vertical ? -1 : chunk; }

  ScheduleResult schedule(const std::vector<Item>& items, const std::vector<std::vector<int>>& preds,
                          const std::vector<int>& topo, bool* has_estimates, bool* all_proven) {
    using Device = interfaces::WorkStage::Device;
    ScheduleResult res;
    std::vector<double> ends(items.size(), 0.0);
    std::vector<char> done(items.size(), 0);
    std::vector<std::pair<ItemKey, double>> layer_chunk_gpu;
    auto layer_chunk_end = [&](int layer, int chunk) -> double {
      const ItemKey k{layer, chunk, -1};
      for (const auto& [key, t] : layer_chunk_gpu) {
        if (key == k) return t;
      }
      return 0.0;
    };
    auto layer_chunk_set = [&](int layer, int chunk, double t) {
      const ItemKey k{layer, chunk, -1};
      for (auto& [key, v] : layer_chunk_gpu) {
        if (key == k) {
          v = std::max(v, t);
          return;
        }
      }
      layer_chunk_gpu.push_back({k, t});
    };
    std::vector<std::tuple<int, int, int>> held;  // (layer, buffer key, slot)
    auto held_find = [&](int layer, int bkey) -> int {
      for (const auto& [l, u, s] : held) {
        if (l == layer && u == bkey) return s;
      }
      return -1;
    };
    auto held_set = [&](int layer, int bkey, int slot) {
      for (auto& [l, u, s] : held) {
        if (l == layer && u == bkey) {
          s = slot;
          return;
        }
      }
      held.push_back({layer, bkey, slot});
    };
    auto preds_done = [&](const std::vector<int>& nodes) -> bool {
      for (int n : nodes) {
        for (int p : preds[size_t(n)]) {
          if (node_block[size_t(p)] == node_block[size_t(n)]) continue;  // internal edge
          if (node_block[size_t(p)] >= 0) {
            // A predecessor inside another block is done once that block is
            // scheduled.
            if (!blocks[size_t(node_block[size_t(p)])].scheduled) return false;
          } else if (!done[size_t(p)]) {
            return false;
          }
        }
      }
      return true;
    };
    auto schedule_block = [&](int b, bool* est, bool* proven, std::string* fail) -> bool {
      WholeMatch& wm = blocks[size_t(b)];
      const MeasuredStageSample* sample = wm.sample;
      const Item& rep = items[size_t(wm.nodes.front())];
      double start = resource_now(sample->device);
      // The whole-layer footprint: the UNION of all physical devices and
      // host-RAM use touched by every stage in S. The block starts only when
      // ALL of those resources and all external inputs are ready.
      bool footprint_ram = false;
      bool footprint_extra[6] = {false, false, false, false, false, false};
      double total_ram_bytes = 0;
      for (int n : wm.nodes) {
        const auto dev = items[size_t(n)].stage->device;
        footprint_extra[static_cast<int>(dev)] = true;
        if (stage_uses_ram(dev)) {
          footprint_ram = true;
          total_ram_bytes += stage_ram_bytes(*items[size_t(n)].stage);
        }
      }
      for (int d = 0; d < 6; ++d) {
        if (footprint_extra[d] && static_cast<int>(sample->device) != d)
          start = std::max(start, resource_now(static_cast<interfaces::WorkStage::Device>(d)));
      }
      bool need_prev_gpu = false;
      bool need_buf = false;
      bool release_buf = false;
      for (int n : wm.nodes) {
        const Item& it = items[size_t(n)];
        for (int dep : preds[size_t(n)]) {
          if (node_block[size_t(dep)] == b) continue;  // internal edge
          start = std::max(start, ends[size_t(dep)]);
        }
        if (it.stage->waits_for_prev_layer_gpu && it.layer > 0) need_prev_gpu = true;
        if (it.stage->waits_for_weight_buffer) need_buf = true;
        if (it.stage->releases_weight_buffer && (!vertical || it.chunk == last_chunk)) release_buf = true;
      }
      if (need_prev_gpu) start = std::max(start, layer_chunk_end(rep.layer - 1, rep.chunk));
      const int bkey = buffer_key(rep.chunk);
      if (need_buf) {
        size_t slot = 0;
        for (size_t i = 1; i < slot_free.size(); ++i) {
          if (slot_free[i] < slot_free[slot]) slot = i;
        }
        start = std::max(start, slot_free[slot]);
        held_set(rep.layer, bkey, int(slot));
        slot_free[slot] = start + sample->ms;
      }
      // Physics contradiction on the measured-block path: zero time for
      // nonzero work or faster than the measured RAM/transfer bus floor is
      // wrong. Peak rates (DiagnosticPeakRates) never veto here.
      {
        bool any_work = false;
        for (int n : wm.nodes) {
          const auto& st = *items[size_t(n)].stage;
          if (st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) any_work = true;
          if (st.device != Device::gpu && st.device != Device::cpu) {
            const double tfloor = transfer_bus_floor_ms(st, *speed, *series_index);
            if (tfloor > 0 && sample->ms < tfloor - 1e-9) {
              if (fail) *fail = "physics contradiction: measured block faster than transfer bus floor";
              return false;
            }
          }
        }
        if (any_work && !(sample->ms > 0)) {
          if (fail) *fail = "physics contradiction: measured block reports zero time for nonzero work";
          return false;
        }
        if (total_ram_bytes > 0 && is_measured_transfer_rate(speed->shared_ram_bytes_per_ms)) {
          const double floor_ram = total_ram_bytes / speed->shared_ram_bytes_per_ms.value;
          if (sample->ms < floor_ram - 1e-9) {
            if (fail) *fail = "physics contradiction: measured block faster than RAM bus floor";
            return false;
          }
        }
      }
      double end = start + sample->ms;
      // Advance EVERY resource the block touches, so later stages on any of
      // them wait for the full block.
      resource_advance(sample->device, end);
      for (int d = 0; d < 6; ++d) {
        if (footprint_extra[d] && static_cast<int>(sample->device) != d)
          resource_advance(static_cast<interfaces::WorkStage::Device>(d), end);
      }
      if (!ram_shared && footprint_ram) {
        // Honor the reservation's finish time on the measured-block path.
        const double ram_end = ram_commit(start, total_ram_bytes, sample->ms);
        end = std::max(end, ram_end);
        // Re-advance RAM-touching timelines to the honored finish.
        for (int d = 0; d < 6; ++d) {
          if (!footprint_extra[d]) continue;
          const auto dev = static_cast<interfaces::WorkStage::Device>(d);
          if (stage_uses_ram(dev)) resource_advance(dev, end);
        }
      }
      if (sample->device == Device::gpu) layer_chunk_set(rep.layer, rep.chunk, end);
      if (release_buf) {
        const int h = held_find(rep.layer, bkey);
        if (h >= 0) slot_free[size_t(h)] = std::max(slot_free[size_t(h)], end);
      }
      for (int n : wm.nodes) {
        ends[size_t(n)] = end;
        done[size_t(n)] = 1;
      }
      wm.scheduled = true;
      (void)est;
      (void)proven;
      // Roofline-vs-measurement diagnostic on the member set: rank with the
      // measurement, record the gap with the measured spread as the bound.
      // Diagnostic only: DiagnosticPeakRates never taint ranking or auth.
      if (peaks) {
        double formula_sum = 0;
        bool formula_ok = true;
        for (int n : wm.nodes) {
          const std::optional<double> f =
              stage_roofline_ms(*items[size_t(n)].stage, peaks, *speed, *series_index, cpu_threads);
          if (!f) {
            formula_ok = false;
            break;
          }
          formula_sum += *f;
        }
        if (formula_ok) {
          emit_measured_time_diff(measured_time_diffs, *scope, *candidate_id, rep.ctx_lo,
                                  "layer:" + std::to_string(rep.layer), formula_sum, sample->ms, sample->sample_count,
                                  sample->spread_ms);
        }
      }
      check_narrower_pass_diffs(measured_time_diffs, *speed, *sample, *scope, *candidate_id, rep.ctx_lo,
                                "layer:" + std::to_string(rep.layer));
      return true;
    };
    auto price_single = [&](int n, bool* est, bool* proven, std::string* fail) -> bool {
      const Item& it = items[size_t(n)];
      const auto& st = *it.stage;
      const int match_rows = it.chunk_rows > 0 ? it.chunk_rows : (it.chunk == -1 ? std::max(1, total_rows) : 1);
      const int clo = it.ctx_lo, chi = it.ctx_hi == it.ctx_lo ? it.ctx_lo + 1 : it.ctx_hi;
      const double w = stage_work(st);
      const WorkBoundResult wb =
          resolve_stage_work_bound(*series_index, st, w, phase, pkey, it.layer, cpu_threads, match_rows, clo, chi,
                                   measured_time_diffs, *scope, *candidate_id, it.ctx_lo);
      const MeasuredStageSample* sample =
          wb.found ? nullptr : find_sample(*speed, st, phase, pkey, clo, chi, match_rows, it.layer, cpu_threads);
      double dur = 0;
      if (wb.found || sample) {
        const double measured_or_bound_ms = wb.found ? wb.ms : sample->ms;
        // Physics contradiction: zero/near-zero time for nonzero work, or
        // faster than the measured transfer / shared RAM bus floor, refuses.
        // Peak rates (DiagnosticPeakRates) never veto a stage here.
        if ((st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) && !(measured_or_bound_ms > 0)) {
          *fail = "physics contradiction: measured stage reports zero time for nonzero work (stage " + st.stage_id +
                  ", layer " + std::to_string(it.layer) + ")";
          return false;
        }
        if (st.device != Device::gpu && st.device != Device::cpu) {
          const double tfloor = transfer_bus_floor_ms(st, *speed, *series_index);
          if (tfloor > 0 && measured_or_bound_ms < tfloor - 1e-9) {
            *fail = "physics contradiction: measured transfer faster than bus floor (stage " + st.stage_id +
                    ", layer " + std::to_string(it.layer) + ")";
            return false;
          }
        } else if (st.device == Device::cpu && stage_ram_bytes(st) > 0 &&
                   is_measured_transfer_rate(speed->shared_ram_bytes_per_ms)) {
          const double ram_floor = stage_ram_bytes(st) / speed->shared_ram_bytes_per_ms.value;
          if (measured_or_bound_ms < ram_floor - 1e-9) {
            *fail = "physics contradiction: measured CPU stage faster than RAM bus floor (stage " + st.stage_id +
                    ", layer " + std::to_string(it.layer) + ")";
            return false;
          }
        }
        // Roofline diagnosis only (DiagnosticPeakRates): never vetoes or
        // changes ranking. Skipped when peaks absent or unpriceable.
        const int diag_cnt = wb.found ? wb.sample_count : sample->sample_count;
        const double diag_spread = wb.found ? wb.spread_ms : sample->spread_ms;
        if (peaks) {
          if (const std::optional<double> roof = stage_roofline_ms(st, peaks, *speed, *series_index, cpu_threads)) {
            emit_measured_time_diff(measured_time_diffs, *scope, *candidate_id, it.ctx_lo, st.stage_id, *roof,
                                    measured_or_bound_ms, diag_cnt, diag_spread);
          }
        }
        if (sample && !wb.found) {
          check_narrower_pass_diffs(measured_time_diffs, *speed, *sample, *scope, *candidate_id, it.ctx_lo, st.stage_id);
        }
        if (wb.found && wb.is_bound) {
          OffloadCandidate::StageTimeBound sb;
          sb.stage_id = st.stage_id;
          sb.layer_index = it.layer;
          sb.kernel = st.kernel;
          sb.work = w;
          sb.bound_ms = wb.ms;
          sb.linear_interp_ms = wb.linear_interp_ms;
          sb.bound_from_samples = wb.bound_from_samples;
          stage_time_bounds.push_back(std::move(sb));
        }
        dur = measured_or_bound_ms;
      } else if (st.device == Device::gpu || st.device == Device::cpu) {
        // Compute / VRAM-bound kernel stages have NO time without a measured
        // point or valid work-axis bound in their exact scope.
        *fail = unmeasured_scope_reason(
            st, it.layer, phase, pkey, cpu_threads,
            wb.series_broken ? "MeasurementSeries invalidated by rule (a)/(b) contradiction" : nullptr);
        return false;
      } else {
        // Transfer stages take exact measurement or two-rule transfer bound +
        // measured fixed costs.
        TransferLookupResult tb;
        const std::optional<double> t = price_transfer_stage(st, *speed, *series_index, it.layer, phase, fail, &tb,
                                                             measured_time_diffs, scope, candidate_id, it.ctx_lo,
                                                             peaks);
        if (!t) return false;
        if (tb.is_bound) {
          OffloadCandidate::StageTimeBound sb;
          sb.stage_id = st.stage_id;
          sb.layer_index = it.layer;
          sb.kernel = st.kernel;
          sb.work = st.bytes;
          sb.bound_ms = tb.ms;
          sb.linear_interp_ms = tb.linear_interp_ms;
          sb.bound_from_samples = tb.bound_from_samples;
          stage_time_bounds.push_back(std::move(sb));
        }
        dur = *t;
      }
      (void)est;
      (void)proven;
      double start = resource_now(st.device);
      for (int dep : preds[size_t(n)]) start = std::max(start, ends[size_t(dep)]);
      if (st.waits_for_prev_layer_gpu && it.layer > 0)
        start = std::max(start, layer_chunk_end(it.layer - 1, it.chunk));
      // The weight-buffer slot resolves FIRST, then host RAM is committed
      // ONCE: a second ram_commit for the same stage would make the upload
      // contend with itself.
      int held_slot = -1;
      if (st.waits_for_weight_buffer) {
        const int bkey = buffer_key(it.chunk);
        size_t slot = 0;
        for (size_t i = 1; i < slot_free.size(); ++i) {
          if (slot_free[i] < slot_free[slot]) slot = i;
        }
        start = std::max(start, slot_free[slot]);
        held_set(it.layer, bkey, int(slot));
        held_slot = int(slot);
      }
      double end = start + dur;
      if (!ram_shared && stage_uses_ram(st.device))
        end = std::max(end, ram_commit(start, stage_ram_bytes(st), dur));
      if (st.waits_for_weight_buffer) {
        slot_free[size_t(held_slot)] = end;  // held until this layer's GPU use releases it
        resource_advance(st.device, end);
        ends[size_t(n)] = end;
        done[size_t(n)] = 1;
        return true;
      }
      resource_advance(st.device, end);
      if (st.device == Device::gpu) layer_chunk_set(it.layer, it.chunk, end);
      if (st.releases_weight_buffer && (!vertical || it.chunk == last_chunk)) {
        const int h = held_find(it.layer, buffer_key(it.chunk));
        if (h >= 0) slot_free[size_t(h)] = std::max(slot_free[size_t(h)], end);
      }
      ends[size_t(n)] = end;
      done[size_t(n)] = 1;
      return true;
    };

    // Member nodes are never priced singly: the main pass processes only
    // free nodes, and each sweep schedules every ready block. The
    // precomputed topological order guarantees progress; the cycle check in
    // build_graph guarantees termination.
    bool progress = true;
    while (progress) {
      progress = false;
      for (size_t b = 0; b < blocks.size(); ++b) {
        if (blocks[b].scheduled) continue;
        if (!preds_done(blocks[b].nodes)) continue;
        std::string bfail;
        if (!schedule_block(int(b), has_estimates, all_proven, &bfail)) {
          res.fail = bfail;
          return res;
        }
        progress = true;
      }
      for (int n : topo) {
        if (done[size_t(n)] || node_block[size_t(n)] >= 0) continue;
        bool ready = true;
        for (int p : preds[size_t(n)]) {
          if (!done[size_t(p)]) {
            ready = false;
            break;
          }
        }
        if (!ready) continue;
        std::string fail;
        if (!price_single(n, has_estimates, all_proven, &fail)) {
          res.fail = fail;
          return res;
        }
        progress = true;
      }
    }
    for (size_t i = 0; i < done.size(); ++i) {
      if (!done[i]) {
        res.fail = "invalid stage graph: a stage was never scheduled";
        return res;
      }
    }
    double finish = 0;
    for (double e : ends) finish = std::max(finish, e);
    res.ok = true;
    res.ms = finish;
    return res;
  }
};

// Validates one layer's stage list: complete nonempty stage work, unique
// stage_ids, in-range non-self dependencies, finite non-negative bytes and
// flops. An empty stage list is missing work: refused, never ranked at 0 ms.
bool validate_stages(const std::vector<interfaces::WorkStage>& stages, std::string* why) {
  if (stages.empty()) {
    *why = "has no stages: a pass covering this layer quotes no stage work";
    return false;
  }
  for (size_t i = 0; i < stages.size(); ++i) {
    const auto& s = stages[i];
    if (s.stage_id.empty()) {
      *why = "stage " + std::to_string(i) + " has an empty stage_id";
      return false;
    }
    for (size_t j = 0; j < i; ++j) {
      if (stages[j].stage_id == s.stage_id) {
        *why = "duplicate stage_id '" + s.stage_id + "'";
        return false;
      }
    }
    for (int dep : s.depends_on) {
      if (dep < 0 || size_t(dep) >= stages.size()) {
        *why = "stage '" + s.stage_id + "' depends on out-of-range stage " + std::to_string(dep);
        return false;
      }
      if (size_t(dep) == i) {
        *why = "stage '" + s.stage_id + "' depends on itself";
        return false;
      }
    }
    if (!std::isfinite(s.bytes) || s.bytes < 0) {
      *why = "stage '" + s.stage_id + "' has non-finite or negative bytes";
      return false;
    }
    if (!std::isfinite(s.flops) || s.flops < 0) {
      *why = "stage '" + s.stage_id + "' has non-finite or negative flops";
      return false;
    }
    for (const auto& item : s.cpu_items) {
      if (!std::isfinite(item.bytes) || item.bytes < 0 || !std::isfinite(item.flops) || item.flops < 0) {
        *why = "stage '" + s.stage_id + "' has a non-finite cpu_item";
        return false;
      }
    }
  }
  return true;
}

// Whole-layer sample match for one (layer, chunk): strict agreement (phase,
// precision, placement, non-empty timing boundary and non-empty kernels,
// context and rows ranges, execution shape, exact layer), every listed stage
// present exactly once in that single layer, no duplicates, no upload-group
// stages, every covered stage's device/kernel/dtype/threads/rows verified,
// and a convex, dependency-safe subgraph. An empty kernel matches NOTHING.
const MeasuredStageSample* match_whole_layer(const SpeedTable& speed, WorkPhase phase, const std::string& pkey,
                                             int layer, const ChunkView& chunk,
                                             const std::vector<interfaces::WorkStage>& stages,
                                             std::vector<int>* matched_out, int cpu_threads) {
  for (const auto& s : speed.measured_stage_ms) {
    if (s.phase != phase) continue;
    if (s.placement_id != pkey) continue;
    if (s.timing_boundary.empty()) continue;  // whole-layer samples carry an explicit boundary
    if (s.kernel.empty()) continue;  // empty block kernel matches NOTHING
    if (s.covered_stages.size() < 2) continue;
    if (s.layer_index != layer) continue;
    if (!sample_matches_scope(s, chunk.ctx_lo, chunk.ctx_hi, chunk.rows)) continue;
    if (s.cpu_threads != cpu_threads) continue;  // threads bind the time
    if (!finite_positive(s.ms)) continue;
    // Zero time for physical work is a contradiction, never a match.
    bool any_work = false;
    for (const auto& st : stages) {
      if (st.bytes > 0 || st.flops > 0) {
        any_work = true;
        break;
      }
    }
    if (any_work && !(s.ms > 0)) continue;
    std::vector<int> matched;
    bool all_here = true;
    for (size_t ci = 0; ci < s.covered_stages.size(); ++ci) {
      const auto& c = s.covered_stages[ci];
      int si = -1;
      for (size_t i = 0; i < stages.size(); ++i) {
        if (stages[i].stage_id == c) {
          si = int(i);
          break;
        }
      }
      if (si < 0 || is_upload_group_stage(stages[size_t(si)])) {
        all_here = false;
        break;
      }
      if (std::find(matched.begin(), matched.end(), si) != matched.end()) {
        all_here = false;  // duplicate: not a set
        break;
      }
      // Every covered stage's device/kernel/dtype verified where declared.
      // An empty kernel on either side matches NOTHING.
      if (!s.covered_devices.empty()) {
        if (s.covered_devices.size() != s.covered_stages.size()) {
          all_here = false;
          break;
        }
        if (s.covered_devices[ci] != stages[size_t(si)].device) {
          all_here = false;
          break;
        }
      } else if (s.device != stages[size_t(si)].device) {
        // Single-device sample must agree where no per-stage list declares it.
        all_here = false;
        break;
      }
      if (!s.covered_kernels.empty()) {
        if (s.covered_kernels.size() != s.covered_stages.size()) {
          all_here = false;
          break;
        }
        const std::string& ek = s.covered_kernels[ci];
        const std::string& ak = stages[size_t(si)].kernel;
        if (ek.empty() || ak.empty() || ek != ak) {
          all_here = false;
          break;
        }
      } else {
        const std::string& ak = stages[size_t(si)].kernel;
        if (s.kernel.empty() || ak.empty()) {
          all_here = false;
          break;
        }
        // Heterogeneous kernels require an explicit per-stage list: a single
        // block kernel alone never authorizes a heterogeneous match.
        // For homogeneous layers the block kernel equals each stage kernel;
        // enforce equality here.
        if (ak != s.kernel) {
          // Allow the block boundary name (e.g. "layer_body") to differ from
          // stage kernels only where per-stage kernels are declared above.
          // Without them, require equality to bind the kernel.
          all_here = false;
          break;
        }
      }
      if (stages[size_t(si)].precision != s.precision) {
        all_here = false;
        break;
      }
      matched.push_back(si);
    }
    if (!all_here) continue;
    *matched_out = std::move(matched);
    return &s;
  }
  return nullptr;
}

// Convexity: no stage outside S is reachable from S and can reach S (such a
// stage would need S's end before it starts and S's start after it ends).
bool convex_block(const std::vector<std::vector<int>>& succ, const std::vector<int>& members) {
  const size_t n = succ.size();
  std::vector<char> in_set(n, 0);
  for (int m : members) in_set[size_t(m)] = 1;
  std::vector<char> from_s(n, 0), to_s(n, 0);
  std::vector<int> stack;
  for (int m : members) {
    if (!from_s[size_t(m)]) {
      from_s[size_t(m)] = 1;
      stack.push_back(m);
    }
  }
  while (!stack.empty()) {
    const int u = stack.back();
    stack.pop_back();
    for (int v : succ[size_t(u)]) {
      if (!from_s[size_t(v)]) {
        from_s[size_t(v)] = 1;
        stack.push_back(v);
      }
    }
  }
  std::vector<std::vector<int>> pred(n);
  for (size_t u = 0; u < n; ++u) {
    for (int v : succ[u]) pred[size_t(v)].push_back(int(u));
  }
  for (int m : members) {
    if (!to_s[size_t(m)]) {
      to_s[size_t(m)] = 1;
      stack.push_back(m);
    }
  }
  while (!stack.empty()) {
    const int u = stack.back();
    stack.pop_back();
    for (int v : pred[size_t(u)]) {
      if (!to_s[size_t(v)]) {
        to_s[size_t(v)] = 1;
        stack.push_back(v);
      }
    }
  }
  for (size_t i = 0; i < n; ++i) {
    if (!in_set[i] && from_s[i] && to_s[i]) return false;
  }
  return true;
}

// Builds the explicit cross-layer/cross-pass DAG for the chunks and runs
// Kahn's topological sort. Returns false with `why` on any cycle (which is
// refused, never priced with an unfinished dependency as t = 0).
struct BuiltGraph {
  std::vector<Item> items;
  std::vector<std::vector<int>> preds;  // per item: predecessor item indices
  std::vector<std::vector<int>> succ;
  std::vector<int> topo;
};

bool build_graph(const std::vector<ChunkView>& chunks, bool vertical, std::string* why, BuiltGraph* out) {
  BuiltGraph g;
  int seq = 0;
  // Upload groups live in pseudo-chunk -1 (vertical: quoted once, in pass 0).
  auto find_upload_idx = [&](size_t layer, size_t stage) -> bool {
    for (const auto& c : chunks) {
      if (c.chunk != 0 || layer >= c.layers->size()) continue;
      const auto& stages = (*c.layers)[layer].stages;
      if (stage < stages.size() && is_upload_group_stage(stages[stage])) return true;
    }
    return false;
  };
  if (vertical) {
    for (size_t l = 0; l < chunks.front().layers->size(); ++l) {
      for (size_t s = 0; s < (*chunks.front().layers)[l].stages.size(); ++s) {
        const auto& st = (*chunks.front().layers)[l].stages[s];
        if (!is_upload_group_stage(st)) continue;
        g.items.push_back({int(l), -1, int(s), &st, 0, 0, 0, seq++});
      }
    }
    for (const auto& c : chunks) {
      for (size_t l = 0; l < c.layers->size(); ++l) {
        for (size_t s = 0; s < (*c.layers)[l].stages.size(); ++s) {
          const auto& st = (*c.layers)[l].stages[s];
          if (is_upload_group_stage(st)) continue;  // uploaded once per layer, never replayed per pass
          g.items.push_back({int(l), c.chunk, int(s), &st, c.ctx_lo, c.ctx_hi, c.rows, seq++});
        }
      }
    }
  } else {
    for (const auto& c : chunks) {
      for (size_t l = 0; l < c.layers->size(); ++l) {
        for (size_t s = 0; s < (*c.layers)[l].stages.size(); ++s) {
          const auto& st = (*c.layers)[l].stages[s];
          g.items.push_back({int(l), c.chunk, int(s), &st, c.ctx_lo, c.ctx_hi, c.rows, seq++});
        }
      }
    }
  }
  auto find_node = [&](int layer, int chunk, int stage_idx) -> int {
    for (size_t i = 0; i < g.items.size(); ++i) {
      const Item& it = g.items[i];
      if (it.layer == layer && it.chunk == chunk && it.stage_idx == stage_idx) return int(i);
    }
    return -1;
  };
  auto kv_writeback_of = [&](int layer, int chunk) -> int {
    for (size_t i = 0; i < g.items.size(); ++i) {
      const Item& it = g.items[i];
      if (it.layer == layer && it.chunk == chunk && it.stage->writes_kv_for_next_pass) return int(i);
    }
    return -1;
  };
  g.preds.assign(g.items.size(), {});
  g.succ.assign(g.items.size(), {});
  auto add_edge = [&](int from, int to) {
    if (from < 0 || to < 0 || from == to) return;
    auto& p = g.preds[size_t(to)];
    if (std::find(p.begin(), p.end(), from) == p.end()) {
      p.push_back(from);
      g.succ[size_t(from)].push_back(to);
    }
  };
  for (size_t i = 0; i < g.items.size(); ++i) {
    const Item& it = g.items[i];
    const std::vector<interfaces::LayerWork>* stages = nullptr;
    if (vertical && it.chunk == -1) {
      stages = chunks.front().layers;
    } else {
      for (const auto& c : chunks) {
        if (c.chunk == it.chunk) {
          stages = c.layers;
          break;
        }
      }
    }
    if (!stages || size_t(it.layer) >= stages->size() ||
        size_t(it.stage_idx) >= (*stages)[size_t(it.layer)].stages.size()) {
      *why = "internal error: item resolves to no stage";
      return false;
    }
    for (int dep : it.stage->depends_on) {
      int target = -1;
      if (vertical && it.chunk >= 0 && find_upload_idx(size_t(it.layer), size_t(dep))) {
        target = find_node(it.layer, -1, dep);  // compute waits for the layer's upload group
      } else {
        target = find_node(it.layer, it.chunk, dep);
      }
      if (target < 0) {
        *why = "stage '" + it.stage->stage_id + "' depends on a stage quoted in no pass";
        return false;
      }
      add_edge(target, int(i));
    }
    // Cross-pass KV visibility: in pass k > 0, attention reads only what
    // pass k - 1 wrote back, never before it writes it.
    if (it.chunk > 0 && is_kv_visible_attn(*it.stage)) {
      const int w = kv_writeback_of(it.layer, it.chunk - 1);
      if (w >= 0) add_edge(w, int(i));
    }
    // Previous-layer GPU chaining: the next layer's front waits for this
    // layer's GPU completion in the same chunk.
    if (it.stage->waits_for_prev_layer_gpu && it.layer > 0) {
      for (size_t j = 0; j < g.items.size(); ++j) {
        const Item& o = g.items[j];
        if (o.layer == it.layer - 1 && o.chunk == it.chunk &&
            o.stage->device == interfaces::WorkStage::Device::gpu) {
          add_edge(int(j), int(i));
        }
      }
    }
  }
  // Kahn's algorithm, deterministic by expansion order.
  std::vector<int> indeg(g.items.size(), 0);
  for (size_t i = 0; i < g.items.size(); ++i) indeg[i] = int(g.preds[i].size());
  std::vector<char> emitted(g.items.size(), 0);
  for (size_t n = 0; n < g.items.size(); ++n) {
    int pick = -1;
    for (size_t i = 0; i < g.items.size(); ++i) {
      if (!emitted[i] && indeg[i] == 0 && (pick < 0 || g.items[i].seq < g.items[size_t(pick)].seq)) pick = int(i);
    }
    if (pick < 0) {
      *why = "invalid stage graph: cycle detected";
      return false;
    }
    emitted[size_t(pick)] = 1;
    g.topo.push_back(pick);
    for (int v : g.succ[size_t(pick)]) indeg[size_t(v)]--;
  }
  *out = std::move(g);
  return true;
}

PhasePrice price_chunks(const std::vector<ChunkView>& chunks, const Placement& placement,
                        const std::optional<int>& buffer_count, const SpeedTable& speed,
                        const std::vector<LogicalMeasurementSeries>& series_index, const DiagnosticPeakRates* peaks,
                        WorkPhase phase, const std::string& candidate_id, const std::string& scope, int cpu_threads,
                        std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  PhasePrice out;
  if (chunks.empty()) {
    out.reason = "no layer work quoted for this phase";
    return out;
  }
  const std::string pkey = make_placement_id(placement);
  const bool vertical = placement.order == interfaces::PrefillOrder::layer_by_layer;
  // L2-quoted buffer pool: any weight-buffer wait without an engaged
  // buffer_count >= 1 refuses; the count is never invented.
  bool needs_buffer = false;
  for (const auto& c : chunks) {
    for (const auto& lw : *c.layers) {
      for (const auto& st : lw.stages) {
        if (st.waits_for_weight_buffer) needs_buffer = true;
      }
    }
  }
  if (needs_buffer && (!buffer_count.has_value() || *buffer_count < 1)) {
    out.reason = "unknown or zero buffer_count: weight streaming requires L2-quoted buffer_count >= 1";
    return out;
  }
  Scheduler sch;
  sch.speed = &speed;
  sch.series_index = &series_index;
  sch.peaks = peaks;
  sch.candidate_id = &candidate_id;
  sch.scope = &scope;
  sch.phase = phase;
  sch.pkey = pkey;
  sch.cpu_threads = cpu_threads;
  sch.measured_time_diffs = measured_time_diffs;
  sch.vertical = vertical;
  sch.last_chunk = chunks.back().chunk;
  const bool has_shared_ram = is_measured_transfer_rate(speed.shared_ram_bytes_per_ms);
  sch.ram_shared = !has_shared_ram;
  sch.ram_bandwidth = has_shared_ram ? speed.shared_ram_bytes_per_ms.value : 0.0;
  sch.total_rows = 0;
  for (const auto& c : chunks) sch.total_rows += c.rows;
  sch.phase_ctx = chunks.front().ctx_lo;
  sch.slot_free.assign(size_t(std::max(1, buffer_count.value_or(1))), 0.0);

  BuiltGraph g;
  std::string why;
  if (!build_graph(chunks, vertical, &why, &g)) {
    out.reason = why;
    return out;
  }
  // Whole-layer replacement candidates per (layer, chunk): matched strictly,
  // then checked convex before replacing.
  std::vector<int> node_block(g.items.size(), -1);
  for (const auto& c : chunks) {
    for (size_t l = 0; l < c.layers->size(); ++l) {
      const auto& stages = (*c.layers)[l].stages;
      std::vector<int> covered_stages;
      const MeasuredStageSample* sample =
          match_whole_layer(speed, phase, pkey, int(l), c, stages, &covered_stages, cpu_threads);
      if (!sample) continue;
      // Member item nodes in this (layer, chunk).
      std::vector<int> nodes;
      for (int si : covered_stages) {
        for (size_t i = 0; i < g.items.size(); ++i) {
          const Item& it = g.items[i];
          if (it.layer == int(l) && it.chunk == c.chunk && it.stage_idx == si) {
            nodes.push_back(int(i));
            break;
          }
        }
      }
      if (nodes.size() != covered_stages.size()) continue;
      if (!convex_block(g.succ, nodes)) continue;  // non-convex: ignore the replacement
      Scheduler::WholeMatch wm;
      wm.sample = sample;
      wm.nodes = std::move(nodes);
      const int b = int(sch.blocks.size());
      sch.blocks.push_back(std::move(wm));
      for (int n : sch.blocks.back().nodes) node_block[size_t(n)] = b;
    }
  }
  sch.node_block = node_block;
  bool has_estimates = false;
  bool all_proven = true;
  ScheduleResult sched = sch.schedule(g.items, g.preds, g.topo, &has_estimates, &all_proven);
  if (!sched.ok) {
    out.reason = sched.fail;
    return out;
  }
  // Whole-pass wall measurement matching the EXACT interval and COMPLETE stage
  // signature of this pass replaces the pass's scheduled steps ONCE (measured
  // truth wins — whether slower or faster than the step sum), unless it is
  // shorter than the pass's measured transfer-bus floor (physics contradiction:
  // rejected, MeasuredTimeDiff recorded, never authorized). The combined_steps
  // MeasuredTimeDiff diagnostic is recorded whenever sample_count >= 2 and
  // |sched.ms - s.ms| > spread (and unconditionally on physics contradiction).
  std::optional<double> wall_ms;
  auto pass_covers_all_items = [&](const MeasuredStageSample& s) {
    if (s.covered_stages.size() != g.items.size() || s.covered_stages.empty()) return false;
    if (s.covered_devices.size() != s.covered_stages.size()) return false;
    if (s.covered_kernels.size() != s.covered_stages.size()) return false;
    struct StageSig {
      std::string id;
      interfaces::WorkStage::Device dev;
      std::string kern;
    };
    std::vector<StageSig> need;
    need.reserve(g.items.size());
    for (const auto& it : g.items) {
      if (it.stage->stage_id.empty() || it.stage->kernel.empty()) return false;
      need.push_back({it.stage->stage_id, it.stage->device, it.stage->kernel});
    }
    std::vector<char> matched(need.size(), 0);
    for (size_t i = 0; i < s.covered_stages.size(); ++i) {
      if (s.covered_stages[i].empty() || s.covered_kernels[i].empty()) return false;
      bool ok = false;
      for (size_t j = 0; j < need.size(); ++j) {
        if (matched[j]) continue;
        if (need[j].id != s.covered_stages[i]) continue;
        if (need[j].dev != s.covered_devices[i]) continue;
        if (need[j].kern != s.covered_kernels[i]) continue;
        matched[j] = 1;
        ok = true;
        break;
      }
      if (!ok) return false;
    }
    return true;
  };
  bool any_pass_work = false;
  double pass_ram_bytes = 0;
  double floor_h2d = 0, floor_d2h = 0, floor_disk = 0, floor_host = 0;
  for (const auto& it : g.items) {
    if (it.stage->bytes > 0 || it.stage->flops > 0 || !it.stage->cpu_items.empty()) any_pass_work = true;
    if (stage_uses_ram(it.stage->device)) {
      if (!it.stage->cpu_items.empty()) {
        for (const auto& ci : it.stage->cpu_items) pass_ram_bytes += ci.bytes;
      } else {
        pass_ram_bytes += it.stage->bytes;
      }
    }
    using Device = interfaces::WorkStage::Device;
    const double st_floor = transfer_bus_floor_ms(*it.stage, speed, series_index);
    if (it.stage->device == Device::pcie_h2d) floor_h2d += st_floor;
    else if (it.stage->device == Device::pcie_d2h) floor_d2h += st_floor;
    else if (it.stage->device == Device::disk) floor_disk += st_floor;
    else if (it.stage->device == Device::host_ram_stage) floor_host += st_floor;
  }
  const double floor_ram =
      (pass_ram_bytes > 0 && is_measured_transfer_rate(speed.shared_ram_bytes_per_ms))
          ? (pass_ram_bytes / speed.shared_ram_bytes_per_ms.value)
          : 0.0;
  const double pass_transfer_floor = std::max({floor_h2d, floor_d2h, floor_disk, floor_host, floor_ram});
  // Fix 7: physics floor for the pass from peak PCIe rates (bytes / peak_bus_rate).
  double pass_physical_floor = 0;
  if (peaks) {
    double phys_h2d = 0, phys_d2h = 0;
    for (const auto& it : g.items) {
      if (it.stage->device == Device::pcie_h2d && it.stage->bytes > 0)
        phys_h2d += physical_min_transfer_ms(it.stage->bytes, *peaks);
      else if (it.stage->device == Device::pcie_d2h && it.stage->bytes > 0)
        phys_d2h += physical_min_transfer_ms(it.stage->bytes, *peaks);
    }
    pass_physical_floor = std::max(phys_h2d, phys_d2h);
  }
  auto emit_pass_diff = [&](const MeasuredStageSample& s) {
    if (!measured_time_diffs) return;
    MeasuredTimeDiff d;
    d.compared_with = MeasuredTimeDiff::ComparedWith::combined_steps;
    d.scope = scope;
    d.candidate_id = candidate_id;
    d.pass_pos = sch.phase_ctx;
    d.stage_id = "pass";
    d.formula_ms = sched.ms;
    d.measured_ms = s.ms;
    d.ratio = sched.ms > 0 ? s.ms / sched.ms : 0.0;
    d.spread_ms = s.spread_ms;
    d.sample_count = s.sample_count;
    d.has_enough_samples = s.sample_count >= 2;
    measured_time_diffs->push_back(std::move(d));
  };
  for (const auto& s : speed.measured_stage_ms) {
    if (s.placement_id != pkey || !std::isfinite(s.ms) || s.ms < 0) continue;
    if (s.phase != phase) continue;
    if ((s.timing_boundary.empty() && s.covered_stages.size() >= 2 && s.layer_index < 0) ||
        (s.timing_boundary == "pass" && s.layer_index < 0)) {
      bool used = false;
      for (const auto& b : sch.blocks) {
        if (b.sample == &s) {
          used = true;
          break;
        }
      }
      if (used) continue;
      const int match_rows = (chunks.size() == 1) ? chunks.front().rows : sch.total_rows;
      const int ctx_lo = chunks.front().ctx_lo;
      const int ctx_hi = chunks.back().ctx_hi;
      if (!sample_matches_scope(s, ctx_lo, ctx_hi, match_rows)) continue;
      if (s.cpu_threads != cpu_threads) continue;
      if (s.kernel.empty()) continue;
      if (!pass_covers_all_items(s)) continue;
      if (any_pass_work && !(s.ms > 0)) {
        emit_pass_diff(s);
        out.reason = "physics contradiction: measured whole pass reports zero time for nonzero work";
        return out;
      }
      if (pass_transfer_floor > 0 && s.ms < pass_transfer_floor - 1e-9) {
        emit_pass_diff(s);
        out.reason = (floor_ram >= pass_transfer_floor - 1e-12 && floor_ram > 0 &&
                      std::max({floor_h2d, floor_d2h, floor_disk, floor_host}) < floor_ram - 1e-12)
                         ? "physics contradiction: measured whole pass faster than RAM bus floor"
                         : "physics contradiction: measured whole pass faster than transfer bus floor";
        return out;
      }
      if (pass_physical_floor > 0 && s.ms < pass_physical_floor - 1e-9) {
        emit_physical_min_diff(measured_time_diffs, scope, candidate_id, sch.phase_ctx, "pass",
                               pass_physical_floor, s.ms, s.sample_count);
        emit_pass_diff(s);
        out.reason = "physics contradiction: measured whole pass faster than physical minimum";
        return out;
      }
      const double spread = s.spread_ms > 0 ? s.spread_ms : 0.0;
      if (s.sample_count >= 2 && std::fabs(sched.ms - s.ms) > spread) {
        emit_pass_diff(s);
      }
      wall_ms = wall_ms ? std::max(*wall_ms, s.ms) : s.ms;
    }
  }
  out.ok = true;
  out.ms = wall_ms ? *wall_ms : sched.ms;
  out.has_estimates = has_estimates;
  out.all_proven = all_proven;
  out.stage_time_bounds = std::move(sch.stage_time_bounds);
  return out;
}

struct SwitchPrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool proven = false;  // measured elapsed time, proven bound, or explicit zero move
};

SwitchPrice price_switch(const PlacementChangeQuote& e, const SpeedTable& speed,
                         const std::vector<LogicalMeasurementSeries>& series_index,
                         std::vector<MeasuredTimeDiff>* diffs_out, const std::string& candidate_id,
                         const DiagnosticPeakRates* peaks = nullptr) {
  SwitchPrice out;
  if (!e.feasible) {
    out.reason = "switch not feasible: L2 proved no legal move";
    return out;
  }
  if (!e.capacity_known) {
    out.reason = "unknown capacity: the switch peak was never quoted";
    return out;
  }
  // Move and return sizes are optional: explicit 0 means no move, while a
  // missing quote is unknown and never silently reads as 0.
  if (!e.coexistence_peak_bytes) {
    out.reason = "unknown switch peak: coexistence_peak_bytes was never quoted";
    return out;
  }
  if (!e.download_bytes) {
    out.reason = "unknown switch move: download_bytes was never quoted";
    return out;
  }
  if (!e.upload_bytes) {
    out.reason = "unknown switch move: upload_bytes was never quoted";
    return out;
  }
  if (!e.return_bytes) {
    out.reason = "unknown switch return: return_bytes was never quoted";
    return out;
  }
  // Directional KV moves: unknown KV is never confused with 0 KV. Where KV
  // does not stay in place, the download, upload, AND staging sizes must all
  // be engaged.
  if (!e.kv_stays_in_place) {
    if (!e.kv_download_bytes) {
      out.reason = "unknown switch KV move: kv_download_bytes was never quoted";
      return out;
    }
    if (!e.kv_upload_bytes) {
      out.reason = "unknown switch KV move: kv_upload_bytes was never quoted";
      return out;
    }
    if (!e.kv_staging_bytes) {
      out.reason = "unknown switch KV move: kv_staging_bytes was never quoted";
      return out;
    }
  }
  if (e.measured_elapsed_ms) {
    if (!std::isfinite(*e.measured_elapsed_ms) || *e.measured_elapsed_ms < 0) {
      out.reason = "invalid switch quote: measured_elapsed_ms is non-finite or negative";
      return out;
    }
    const double m = *e.measured_elapsed_ms;
    double floor = 0;
    bool floor_known = false;
    double phys_floor = 0;
    auto add_pcie_floor = [&](uint64_t bytes, bool h2d, HostMemoryClass mem_class) {
      if (bytes == 0) return;
      const auto dev = h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
      const TransferLookupResult tb =
          resolve_transfer_work_bound(series_index, dev, mem_class, double(bytes), nullptr, "switch", candidate_id,
                                      std::nullopt, h2d ? "switch_h2d" : "switch_d2h");
      if (!tb.found) return;
      floor += tb.ms;
      floor_known = true;
      if (is_measured_fixed_cost(speed.copy_start_ms)) floor += speed.copy_start_ms.value;
      if (peaks) phys_floor += physical_min_transfer_ms(double(bytes), *peaks);
    };
    add_pcie_floor(*e.download_bytes, false, e.download_memory_class);
    add_pcie_floor(*e.upload_bytes, true, e.upload_memory_class);
    if (!e.kv_stays_in_place) {
      add_pcie_floor(*e.kv_download_bytes, false, e.kv_download_memory_class);
      add_pcie_floor(*e.kv_upload_bytes, true, e.kv_upload_memory_class);
      if (*e.kv_staging_bytes > 0 && is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
        floor += double(*e.kv_staging_bytes) / speed.shared_ram_bytes_per_ms.value;
        floor_known = true;
      }
    }
    if ((e.needs_drain || e.needs_rebuild) && is_measured_fixed_cost(speed.sync_ms)) {
      floor += speed.sync_ms.value;
      floor_known = true;
    }
    if (e.needs_graph_capture && is_measured_fixed_cost(speed.graph_capture_ms)) {
      floor += speed.graph_capture_ms.value;
      floor_known = true;
    }
    const bool any_bytes = *e.download_bytes > 0 || *e.upload_bytes > 0 ||
                           (!e.kv_stays_in_place &&
                            (*e.kv_download_bytes > 0 || *e.kv_upload_bytes > 0 || *e.kv_staging_bytes > 0));
    const bool any_work = any_bytes || e.needs_drain || e.needs_rebuild || e.needs_graph_capture;
    if (any_work && !(m > 0)) {
      out.reason = "physics contradiction: measured switch reports zero time for nonzero move";
      return out;
    }
    if (floor_known && m < floor - 1e-9) {
      out.reason = "physics contradiction: measured switch faster than bus floor";
      return out;
    }
    if (phys_floor > 0 && m < phys_floor - 1e-9) {
      emit_physical_min_diff(diffs_out, "switch", candidate_id, std::nullopt, "switch", phys_floor, m, 2);
      out.reason = "physics contradiction: measured switch faster than physical minimum";
      return out;
    }
    out.ms = m;
    out.ok = true;
    out.proven = true;
    return out;
  }
  const struct Dir {
    uint64_t bytes;
    bool h2d;
    HostMemoryClass mem_class;
    const char* what;
  } dirs[] = {{*e.download_bytes, false, e.download_memory_class, "download"},
              {*e.upload_bytes, true, e.upload_memory_class, "upload"}};
  for (const auto& d : dirs) {
    if (d.bytes == 0) continue;
    const auto dev = d.h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
    bool phys_violation = false;
    const TransferLookupResult tb = resolve_transfer_work_bound(series_index, dev, d.mem_class, double(d.bytes),
                                                                diffs_out, "switch", candidate_id, std::nullopt, d.what,
                                                                peaks, &phys_violation);
    if (phys_violation) {
      out.reason = std::string("physics contradiction: measured switch transfer faster than physical minimum for ") +
                   d.what;
      return out;
    }
    if (!tb.found) {
      out.reason = std::string("unmeasured scope: switch ") + (d.h2d ? "pcie_h2d" : "pcie_d2h") + " (" +
                   (d.mem_class == HostMemoryClass::pinned ? "pinned" : "pageable") +
                   ", bytes=" + fmt_scope_num(double(d.bytes)) + ") for " + d.what +
                   (tb.series_broken ? " (MeasurementSeries invalidated by rule (a)/(b) contradiction)" : "");
      return out;
    }
    out.has_estimates = true;
    out.ms += tb.ms;
    if (!is_measured_fixed_cost(speed.copy_start_ms)) {
      out.reason = "unmeasured scope: switch fixed cost copy_start_ms";
      return out;
    }
    out.ms += speed.copy_start_ms.value;
  }
  if (!e.kv_stays_in_place) {
    const struct KDir {
      uint64_t bytes;
      bool h2d;
      HostMemoryClass mem_class;
      const char* what;
    } kdirs[] = {{*e.kv_download_bytes, false, e.kv_download_memory_class, "kv_download"},
                 {*e.kv_upload_bytes, true, e.kv_upload_memory_class, "kv_upload"}};
    for (const auto& d : kdirs) {
      if (d.bytes == 0) continue;
      const auto dev = d.h2d ? interfaces::WorkStage::Device::pcie_h2d : interfaces::WorkStage::Device::pcie_d2h;
      bool phys_violation = false;
      const TransferLookupResult tb = resolve_transfer_work_bound(series_index, dev, d.mem_class, double(d.bytes),
                                                                  diffs_out, "switch", candidate_id, std::nullopt,
                                                                  d.what, peaks, &phys_violation);
      if (phys_violation) {
        out.reason = std::string("physics contradiction: measured switch transfer faster than physical minimum for ") +
                     d.what;
        return out;
      }
      if (!tb.found) {
        out.reason = std::string("unmeasured scope: switch ") + (d.h2d ? "pcie_h2d" : "pcie_d2h") + " (" +
                     (d.mem_class == HostMemoryClass::pinned ? "pinned" : "pageable") +
                     ", bytes=" + fmt_scope_num(double(d.bytes)) + ") for " + d.what +
                     (tb.series_broken ? " (MeasurementSeries invalidated by rule (a)/(b) contradiction)" : "");
        return out;
      }
      out.has_estimates = true;
      out.ms += tb.ms;
      if (!is_measured_fixed_cost(speed.copy_start_ms)) {
        out.reason = "unmeasured scope: switch fixed cost copy_start_ms";
        return out;
      }
      out.ms += speed.copy_start_ms.value;
    }
    if (*e.kv_staging_bytes > 0) {
      if (!is_measured_transfer_rate(speed.shared_ram_bytes_per_ms)) {
        out.reason = "unmeasured scope: switch kv_staging (shared_ram_bytes_per_ms)";
        return out;
      }
      out.has_estimates = true;
      out.ms += double(*e.kv_staging_bytes) / speed.shared_ram_bytes_per_ms.value;
    }
  }
  if (e.needs_drain || e.needs_rebuild) {
    if (!is_measured_fixed_cost(speed.sync_ms)) {
      out.reason = "unmeasured scope: switch fixed cost sync_ms";
      return out;
    }
    out.has_estimates = true;
    out.ms += speed.sync_ms.value;
  }
  if (e.needs_graph_capture) {
    if (!is_measured_fixed_cost(speed.graph_capture_ms)) {
      out.reason = "unmeasured scope: switch fixed cost graph_capture_ms";
      return out;
    }
    out.has_estimates = true;
    out.ms += speed.graph_capture_ms.value;
  }
  if (!std::isfinite(out.ms) || out.ms < 0) {
    out.reason = "switch price is non-finite";
    return out;
  }
  const bool zero_move = *e.download_bytes == 0 && *e.upload_bytes == 0 &&
                         (e.kv_stays_in_place || (*e.kv_download_bytes == 0 && *e.kv_upload_bytes == 0 &&
                                                  *e.kv_staging_bytes == 0));
  out.proven = zero_move && !e.needs_drain && !e.needs_rebuild && !e.needs_graph_capture;
  out.ok = true;
  return out;
}

struct DecodePrice {
  bool ok = false;
  std::string reason;
  double total_ms = 0;
  double first_round_ms = 0;
  double worst_ms_per_token = 0;
  double avg_ms_per_token = 0;
  bool has_estimates = false;
  bool all_proven = true;
  std::vector<OffloadCandidate::StageTimeBound> stage_time_bounds;
};

// Validates that passes cover the EXACT prompt span [base, base + rows) with
// zero gaps, zero overlaps, and positive widths, then prices each pass's OWN
// layers.
PhasePrice price_prefill(const PhaseQuote& phase, const SpeedTable& speed,
                         const std::vector<LogicalMeasurementSeries>& series_index, const DiagnosticPeakRates* peaks,
                         const std::string& candidate_id, int prompt_rows, int reused_prefix, bool decode_runs,
                         int cpu_threads, std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  PhasePrice out;
  if (!phase.capacity_known) {
    out.reason = "unknown capacity: L2 quoted no fit for this phase";
    return out;
  }
  if (!phase.fits) {
    out.reason = "over budget: this phase does not fit";
    return out;
  }
  const bool cached_reply = (prompt_rows <= 0 && reused_prefix > 0);
  (void)decode_runs;
  if (prompt_rows <= 0 && !cached_reply) {
    if (!phase.passes.empty()) {
      out.reason = "prefill passes quoted but prompt_rows == 0";
      return out;
    }
    out.ok = true;
    out.ms = 0;
    return out;
  }
  if (phase.passes.empty()) {
    out.reason = cached_reply ? "no replay or tail recomputation quoted for cached prompt"
                              : "no layer work quoted for this phase";
    return out;
  }
  // Exact contiguous cover of [reused_prefix, reused_prefix + prompt_rows),
  // or for a fully cached reply (prompt_rows == 0, reused_prefix > 0,
  // decode_runs), the replay_head or tail recomputation span ending at
  // reused_prefix (core/exec/generation.cpp:256-287).
  int expect = cached_reply ? phase.passes.front().context_pos : reused_prefix;
  if (cached_reply && (expect < 0 || expect >= reused_prefix)) {
    out.reason = "invalid cached replay/tail span start";
    return out;
  }
  size_t n_layers = 0;
  for (size_t k = 0; k < phase.passes.size(); ++k) {
    const PassWorkQuote& pass = phase.passes[k];
    if (pass.rows <= 0) {
      out.reason = "prefill pass " + std::to_string(k) + " has non-positive rows";
      return out;
    }
    if (phase.placement.rows_per_pass > 0 && pass.rows > phase.placement.rows_per_pass) {
      out.reason = "prefill pass " + std::to_string(k) + " exceeds rows_per_pass";
      return out;
    }
    if (pass.context_pos != expect) {
      out.reason = "incomplete/gapped/overlapping prefill span at pass " + std::to_string(k);
      return out;
    }
    expect += pass.rows;
    if (pass.layers.empty()) {
      out.reason = "prefill pass " + std::to_string(k) + " quotes no layer work";
      return out;
    }
    if (k == 0) {
      n_layers = pass.layers.size();
    } else if (pass.layers.size() != n_layers) {
      out.reason = "prefill pass " + std::to_string(k) + " quotes a different layer count";
      return out;
    }
    for (size_t l = 0; l < pass.layers.size(); ++l) {
      const auto& lw = pass.layers[l];
      if (!lw.valid) {
        out.reason = "invalid LayerWork at pass " + std::to_string(k) + " layer " + std::to_string(l) + ": " + lw.error;
        return out;
      }
      if (lw.layer_index != int(l)) {
        out.reason = "prefill pass " + std::to_string(k) + " layer " + std::to_string(l) + " carries layer_index " +
                     std::to_string(lw.layer_index);
        return out;
      }
      if (lw.rows != pass.rows || lw.context_pos != pass.context_pos) {
        out.reason = "prefill pass " + std::to_string(k) + " layer " + std::to_string(l) +
                     " carries mismatching rows/context_pos";
        return out;
      }
      std::string why;
      if (!validate_stages(lw.stages, &why)) {
        out.reason = "prefill pass " + std::to_string(k) + " layer " + std::to_string(l) + ": " + why;
        return out;
      }
    }
  }
  if (expect != reused_prefix + prompt_rows) {
    out.reason = "incomplete prefill span: passes cover " + std::to_string(expect - reused_prefix) + " of " +
                 std::to_string(prompt_rows) + " rows";
    return out;
  }
  std::vector<ChunkView> chunks;
  for (size_t k = 0; k < phase.passes.size(); ++k) {
    const PassWorkQuote& pass = phase.passes[k];
    chunks.push_back({pass.context_pos, pass.context_pos + pass.rows, pass.rows, &pass.layers, int(k)});
  }
  return price_chunks(chunks, phase.placement, phase.buffer_count, speed, series_index, peaks, WorkPhase::prefill,
                      candidate_id, "prefill", cpu_threads, measured_time_diffs);
}

// Validates that decode intervals cover the EXACT decode span
// [base, base + remaining) with zero gaps and overlaps, then prices each
// interval's round directly from its own layers.
DecodePrice price_decode(const PhaseQuote& phase, const SpeedTable& speed,
                          const std::vector<LogicalMeasurementSeries>& series_index, const DiagnosticPeakRates* peaks,
                          const std::string& candidate_id, int remaining_decode_tokens, int decode_base,
                          int cpu_threads, std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  DecodePrice out;
  if (remaining_decode_tokens <= 0) {
    out.ok = true;
    return out;
  }
  if (!phase.capacity_known) {
    out.reason = "unknown capacity: L2 quoted no fit for this phase";
    return out;
  }
  if (!phase.fits) {
    out.reason = "over budget: this phase does not fit";
    return out;
  }
  if (phase.decode_intervals.empty()) {
    out.reason = "no layer work quoted for this phase";
    return out;
  }
  int expect = decode_base;
  size_t n_layers = 0;
  for (size_t j = 0; j < phase.decode_intervals.size(); ++j) {
    const DecodeIntervalQuote& iv = phase.decode_intervals[j];
    if (iv.decode_rows <= 0) {
      out.reason = "decode interval " + std::to_string(j) + " has non-positive decode_rows";
      return out;
    }
    if (!std::isfinite(iv.tokens_per_round) || iv.tokens_per_round <= 0) {
      out.reason = "decode interval " + std::to_string(j) + " has non-finite or non-positive tokens_per_round";
      return out;
    }
    if (iv.context_begin != expect || iv.context_end <= iv.context_begin) {
      out.reason = "incomplete/gapped/overlapping decode span at interval " + std::to_string(j);
      return out;
    }
    expect = iv.context_end;
    if (iv.layers.empty()) {
      out.reason = "decode interval " + std::to_string(j) + " quotes no layer work";
      return out;
    }
    if (j == 0) {
      n_layers = iv.layers.size();
    } else if (iv.layers.size() != n_layers) {
      out.reason = "decode interval " + std::to_string(j) + " quotes a different layer count";
      return out;
    }
    for (size_t l = 0; l < iv.layers.size(); ++l) {
      const auto& lw = iv.layers[l];
      if (!lw.valid) {
        out.reason = "invalid LayerWork at decode interval " + std::to_string(j) + " layer " + std::to_string(l) +
                     ": " + lw.error;
        return out;
      }
      if (lw.layer_index != int(l)) {
        out.reason = "decode interval " + std::to_string(j) + " layer " + std::to_string(l) + " carries layer_index " +
                     std::to_string(lw.layer_index);
        return out;
      }
      if (lw.rows != iv.decode_rows || lw.context_pos < iv.context_begin || lw.context_pos >= iv.context_end) {
        out.reason = "decode interval " + std::to_string(j) + " layer " + std::to_string(l) +
                     " carries mismatching rows/context_pos";
        return out;
      }
      std::string why;
      if (!validate_stages(lw.stages, &why)) {
        out.reason = "decode interval " + std::to_string(j) + " layer " + std::to_string(l) + ": " + why;
        return out;
      }
    }
  }
  if (expect != decode_base + remaining_decode_tokens) {
    out.reason = "incomplete decode span: intervals cover " + std::to_string(expect - decode_base) + " of " +
                 std::to_string(remaining_decode_tokens) + " tokens";
    return out;
  }
  double total = 0, worst = 0;
  bool has_estimates = false;
  bool all_proven = true;
  for (size_t j = 0; j < phase.decode_intervals.size(); ++j) {
    const DecodeIntervalQuote& iv = phase.decode_intervals[j];
    const ChunkView chunk{iv.context_begin, iv.context_end, iv.decode_rows, &iv.layers, int(j)};
    PhasePrice round = price_chunks({chunk}, phase.placement, phase.buffer_count, speed, series_index, peaks,
                                    WorkPhase::decode, candidate_id, "decode", cpu_threads, measured_time_diffs);
    if (!round.ok) {
      out.reason = round.reason;
      return out;
    }
    has_estimates = has_estimates || round.has_estimates;
    all_proven = all_proven && round.all_proven;
    const double ms_per_token = round.ms / iv.tokens_per_round;
    if (!std::isfinite(ms_per_token) || ms_per_token < 0) {
      out.reason = "decode round price is non-finite";
      return out;
    }
    total += ms_per_token * double(iv.context_end - iv.context_begin);
    worst = std::max(worst, ms_per_token);
    if (j == 0) out.first_round_ms = round.ms;
    out.stage_time_bounds.insert(out.stage_time_bounds.end(), round.stage_time_bounds.begin(), round.stage_time_bounds.end());
  }
  out.ok = true;
  out.total_ms = total;
  out.worst_ms_per_token = worst;
  out.avg_ms_per_token = total / double(remaining_decode_tokens);
  out.has_estimates = has_estimates;
  out.all_proven = all_proven;
  return out;
}

}  // namespace

SwitchSaving evaluate_switch(int remaining_tokens, double stay_ms, double switch_plan_ms, double switch_ms,
                           double incremental_return_ms, double estimate_error_ms) {
  SwitchSaving out;
  out.remaining_tokens = remaining_tokens;
  out.stay_ms = stay_ms;
  out.switch_plan_ms = switch_plan_ms;
  out.switch_ms = switch_ms;
  out.incremental_return_ms = incremental_return_ms;
  out.estimate_error_ms = estimate_error_ms;
  if (remaining_tokens <= 0 || !std::isfinite(stay_ms) || stay_ms < 0 || !std::isfinite(switch_plan_ms) ||
      switch_plan_ms < 0 || !std::isfinite(switch_ms) || switch_ms < 0 || !std::isfinite(incremental_return_ms) ||
      incremental_return_ms < 0 || !std::isfinite(estimate_error_ms) || estimate_error_ms < 0) {
    // Any negative or non-finite input invalidates the evaluation: a
    // negative estimate_error_ms in particular never makes a losing switch
    // pass.
    out.valid = false;
    out.should_switch = false;
    return out;
  }
  out.valid = true;
  // The return cost already inside switch_ms is never deducted twice:
  // incremental_return_ms carries only the extra, non-double-counted part.
  out.conservative_net_saving = (stay_ms - switch_plan_ms) - switch_ms - incremental_return_ms - estimate_error_ms;
  out.should_switch = out.conservative_net_saving > 0;
  return out;
}

std::vector<OffloadCandidate> rank_candidates(const RankInputs& in, std::vector<RejectedCandidate>* refused,
                                              std::vector<MeasuredTimeDiff>* measured_time_diffs) {
  auto refuse = [&](const std::string& id, const std::string& reason) {
    if (refused) refused->push_back({id, reason});
  };
  if (in.candidates.empty()) {
    refuse("", "no candidates to rank");
    return {};
  }
  if (in.request_work.prompt_rows < 0 || in.request_work.remaining_decode_tokens < 0) {
    refuse("", "negative prompt_rows or remaining_decode_tokens");
    return {};
  }
  if (in.cpu_threads < 1) {
    refuse("", "no CPU pool: cpu_threads is missing or not positive");
    return {};
  }
  // Every gate input must be finite and non-negative, or nothing is ranked.
  if ((!std::isfinite(in.speed_limits.min_tokens_per_second) || in.speed_limits.min_tokens_per_second < 0) ||
      (!std::isfinite(in.speed_limits.chat_decode_ms_per_token) || in.speed_limits.chat_decode_ms_per_token < 0) ||
      (!std::isfinite(in.speed_limits.chat_ttft_ms) || in.speed_limits.chat_ttft_ms < 0)) {
    refuse("", "invalid gate: a gate input is negative or non-finite");
    return {};
  }

  const std::vector<LogicalMeasurementSeries> series_index = build_measurement_series_index(in.speed);
  std::vector<OffloadCandidate> priced;
  for (const CandidateQuote& q : in.candidates) {
    const std::string& id = q.candidate_id.empty() ? std::string("<unnamed>") : q.candidate_id;
    if (q.candidate_id.empty()) {
      refuse(id, "missing candidate_id");
      continue;
    }
    const bool decode_runs = in.request_work.remaining_decode_tokens > 0;
    const bool emits_first_token =
        (in.request_work.prompt_rows > 0 || in.request_work.reused_prefix > 0 || decode_runs);
    const bool pre_delivery_prefill_to_decode =
        (emits_first_token && q.prefill_to_decode && q.prefill_to_decode->runs_before_first_token);
    const bool run_prefill_to_decode = (decode_runs || pre_delivery_prefill_to_decode);
    // Edge presence: a switch edge is quoted whenever the placements differ.
    // A supplied current_to_prefill edge always needs the verified current
    // placement and must run exactly current -> prefill.
    if (q.current_to_prefill) {
      if (!in.has_current_placement) {
        refuse(id, "current_to_prefill edge supplied without verified current_placement");
        continue;
      }
      if (!placement_equal(q.current_to_prefill->from_placement, in.current_placement) ||
          !placement_equal(q.current_to_prefill->to_placement, q.prefill.placement)) {
        refuse(id, "edge mismatch: current_to_prefill runs a different placement change");
        continue;
      }
    } else if (in.has_current_placement && !placement_equal(in.current_placement, q.prefill.placement)) {
      refuse(id, "no transition quote: current_to_prefill is missing for a changed prefill placement");
      continue;
    }
    if (run_prefill_to_decode && q.prefill_to_decode) {
      if (!placement_equal(q.prefill_to_decode->from_placement, q.prefill.placement) ||
          !placement_equal(q.prefill_to_decode->to_placement, q.decode.placement)) {
        refuse(id, "edge mismatch: prefill_to_decode runs a different placement change");
        continue;
      }
    } else if (!placement_equal(q.prefill.placement, q.decode.placement) && decode_runs && !q.prefill_to_decode) {
      refuse(id, "no transition quote: prefill_to_decode is missing for a changed decode placement");
      continue;
    }

    // Bytes counted by formula or measurement start unproven; an estimated
    // byte quote never authorizes execution.
    bool has_estimates = (q.bytes_counted_by == interfaces::BytesCountedBy::estimate);
    bool all_proven = (q.bytes_counted_by != interfaces::BytesCountedBy::estimate);
    // Routing and access-pattern proof: every executed LayerWork must carry
    // measured or formula-counted routing and physical host/CPU access
    // partitions, never guesses. Any estimated partition blocks authorization.
    auto check_layer_tags = [&](const std::vector<interfaces::LayerWork>& layers) -> bool {
      for (const auto& lw : layers) {
        if (lw.routing_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.access_pattern_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.gpu_pcie_kv_counted_by == interfaces::BytesCountedBy::estimate ||
            lw.cpu_ram_kv_counted_by == interfaces::BytesCountedBy::estimate) {
          return false;
        }
      }
      return true;
    };
    bool routing_ok = true;
    for (const auto& pass : q.prefill.passes) {
      if ((in.request_work.prompt_rows > 0 || in.request_work.reused_prefix > 0 || !q.prefill.passes.empty()) &&
          !check_layer_tags(pass.layers))
        routing_ok = false;
    }
    for (const auto& iv : q.decode.decode_intervals) {
      if (decode_runs && !check_layer_tags(iv.layers)) routing_ok = false;
    }
    // Estimated routing or access patterns are estimates too: they clear
    // execution authorization just like any other formula estimate.
    if (!routing_ok) has_estimates = true;
    const DiagnosticPeakRates* diag_peaks = in.diagnostic_peaks ? &*in.diagnostic_peaks : nullptr;
    std::vector<MeasuredTimeDiff> local_diffs;
    std::vector<MeasuredTimeDiff>* diffs_sink = measured_time_diffs ? measured_time_diffs : &local_diffs;
    const size_t diffs_before_prefill = diffs_sink->size();
    double current_to_prefill_ms = 0;
    if (q.current_to_prefill) {
      SwitchPrice s =
          price_switch(*q.current_to_prefill, in.speed, series_index, diffs_sink, q.candidate_id, diag_peaks);
      if (!s.ok) {
        refuse(id, s.reason);
        continue;
      }
      current_to_prefill_ms = s.ms;
      has_estimates = has_estimates || s.has_estimates;
      all_proven = all_proven && s.proven;
    }
    PhasePrice pre = price_prefill(q.prefill, in.speed, series_index, diag_peaks, q.candidate_id,
                                   in.request_work.prompt_rows, in.request_work.reused_prefix, decode_runs,
                                   in.cpu_threads, diffs_sink);
    if (!pre.ok) {
      refuse(id, pre.reason);
      continue;
    }
    has_estimates = has_estimates || pre.has_estimates;
    all_proven = all_proven && pre.all_proven;
    double prefill_to_decode_ms = 0;
    if (run_prefill_to_decode && q.prefill_to_decode) {
      SwitchPrice s2 =
          price_switch(*q.prefill_to_decode, in.speed, series_index, diffs_sink, q.candidate_id, diag_peaks);
      if (!s2.ok) {
        refuse(id, s2.reason);
        continue;
      }
      prefill_to_decode_ms = s2.ms;
      has_estimates = has_estimates || s2.has_estimates;
      all_proven = all_proven && s2.proven;
    }
    DecodePrice dec;
    if (decode_runs) {
      dec = price_decode(q.decode, in.speed, series_index, diag_peaks, q.candidate_id,
                         in.request_work.remaining_decode_tokens,
                         in.request_work.reused_prefix + in.request_work.prompt_rows, in.cpu_threads, diffs_sink);
      if (!dec.ok) {
        refuse(id, dec.reason);
        continue;
      }
      has_estimates = has_estimates || dec.has_estimates;
      all_proven = all_proven && dec.all_proven;
    } else {
      dec.ok = true;
    }
    const double prefill_ms = pre.ms;
    const double switch_ms = current_to_prefill_ms + prefill_to_decode_ms;
    // TTFT is the first-token event per core/exec/generation.cpp:256-287 and
    // :644-663: current_to_prefill + prefill (or replay_head / tail
    // recomputation for cached replies) + any pre-delivery prefill_to_decode
    // transition (e.g. returning the prefill loan before deliver(r), even
    // for a first-token-only reply with no steady decode rounds after it).
    // Post-delivery transitions and steady decode rounds stay excluded.
    const double pre_delivery_prefill_to_decode_ms = pre_delivery_prefill_to_decode ? prefill_to_decode_ms : 0.0;
    const double ttft_ms = current_to_prefill_ms + prefill_ms + pre_delivery_prefill_to_decode_ms;
    const double whole = prefill_ms + switch_ms + (decode_runs ? dec.total_ms : 0);

    // Execution authorization gates: the decode floor and the two relative
    // bars against the same chat baseline. Estimates are ranked (labeled)
    // but never authorized: authorization needs measured elapsed time (or a
    // proven conservative bound) for every executed stage and switch edge,
    // an issued quote reference, and non-estimated bytes, routing, and
    // access patterns.
    if (decode_runs && in.speed_limits.min_tokens_per_second > 0) {
      const double avg_tok_s = dec.avg_ms_per_token > 0 ? 1000.0 / dec.avg_ms_per_token
                                                        : std::numeric_limits<double>::infinity();
      const double worst_tok_s = dec.worst_ms_per_token > 0 ? 1000.0 / dec.worst_ms_per_token
                                                            : std::numeric_limits<double>::infinity();
      if (!(avg_tok_s >= in.speed_limits.min_tokens_per_second && worst_tok_s >= in.speed_limits.min_tokens_per_second)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "below the decode floor: %.1f tok/s under %.1f min_tokens_per_second",
                      std::min(avg_tok_s, worst_tok_s), in.speed_limits.min_tokens_per_second);
        refuse(id, buf);
        continue;
      }
    }
    if (decode_runs && in.speed_limits.chat_decode_ms_per_token > 0) {
      if (dec.avg_ms_per_token > in.speed_limits.chat_decode_ms_per_token * 1.01 ||
          dec.worst_ms_per_token > in.speed_limits.chat_decode_ms_per_token * 1.01) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "chat decode more than 1%% slower: %.4f ms/token over baseline %.4f",
                      std::max(dec.avg_ms_per_token, dec.worst_ms_per_token), in.speed_limits.chat_decode_ms_per_token);
        refuse(id, buf);
        continue;
      }
    }
    // The TTFT bar always binds where set, even with a cached (empty) prompt:
    // a 50 ms TTFT against a 1 ms baseline refuses.
    if (in.speed_limits.chat_ttft_ms > 0) {
      if (ttft_ms > in.speed_limits.chat_ttft_ms * 1.05) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "chat TTFT more than 5%% slower: %.3f ms over baseline %.3f", ttft_ms,
                      in.speed_limits.chat_ttft_ms);
        refuse(id, buf);
        continue;
      }
    }

    OffloadCandidate c;
    c.candidate_id = q.candidate_id;
    c.quote_epoch = q.epoch;
    c.quote_id = q.quote_id;
    c.prefill = q.prefill.placement;
    c.decode = q.decode.placement;
    c.gpu_layers = q.prefill.placement.gpu_layers;
    c.gpu_experts_per_layer = q.prefill.placement.gpu_experts_per_layer;
    c.rows_per_pass = q.prefill.placement.rows_per_pass;
    c.whole_ms = whole;
    c.prefill_ms = prefill_ms;
    c.decode_ms = decode_runs ? dec.total_ms : 0;
    c.switch_ms = switch_ms;
    c.ttft_ms = ttft_ms;
    c.ms_per_token = decode_runs ? dec.avg_ms_per_token : 0;
    c.has_estimates = has_estimates;
    bool quote_ok = q.epoch > 0 && !q.quote_id.empty() && q.issued_quote.valid() &&
                    q.issued_quote.epoch() == q.epoch && q.issued_quote.quote_id() == q.quote_id;
    if (quote_ok && q.issued_quote.is_replacement()) {
      quote_ok = decode_runs && q.issued_quote.matches_replacement(q.prefill.placement, q.decode, q.prefill_to_decode,
                                                                    in.request_work.remaining_decode_tokens);
    }
    c.all_stage_times_measured = all_proven && !has_estimates;
    c.authorized_for_execution = quote_ok && routing_ok && all_proven && !has_estimates;
    c.stage_time_bounds = std::move(pre.stage_time_bounds);
    if (decode_runs) {
      c.stage_time_bounds.insert(c.stage_time_bounds.end(), dec.stage_time_bounds.begin(), dec.stage_time_bounds.end());
    }
    // Stamp the exact originating input key onto the ranked result so no table
    // builder or wrapper can relabel it.
    c.cpu_threads = in.cpu_threads;
    c.speed_table_version = in.speed.version;
    c.speed_limits = in.speed_limits;
    c.request_work = in.request_work;
    c.current_placement = in.current_placement;
    c.has_current_placement = in.has_current_placement;
    // Any wider-is-slower or outside-spread formula gap priced for this
    // candidate marks it for diagnosis. Marking never alters the order.
    for (size_t i = diffs_before_prefill; i < diffs_sink->size(); ++i) {
      const auto& a = (*diffs_sink)[i];
      if (a.candidate_id == q.candidate_id && a.has_enough_samples) {
        c.timing_looks_wrong = true;
        break;
      }
    }
    if (!std::isfinite(whole) || whole < 0) continue;
    priced.push_back(c);
  }

  // Collapse duplicate candidate_ids to the cheapest quote.
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (a.candidate_id != b.candidate_id) return a.candidate_id < b.candidate_id;
    return *a.whole_ms < *b.whole_ms;
  });
  priced.erase(std::unique(priced.begin(), priced.end(),
                           [](const OffloadCandidate& a, const OffloadCandidate& b) {
                             return a.candidate_id == b.candidate_id;
                           }),
               priced.end());

  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.candidate_id < b.candidate_id;
  });
  return priced;
}

namespace {

// One candidate's exact offline evaluations: each evaluated prompt length
// with ITS exact whole_ms, authorization, estimates, and quote. Nothing is
// ever interpolated between evaluations, extrapolated past them, or carried
// across prompt lengths.
struct ExactModel {
  std::string candidate_id;
  struct Point {
    int rows = 0;
    double whole = 0;
    bool authorized = false;
    bool has_estimates = true;
    uint64_t quote_epoch = 0;
    std::string quote_id;
    Placement prefill;
    Placement decode;
    int rows_per_pass = 0;
    // Proven-piece coverage (-1: an exact evaluated point, valid only at rows).
    int piece_lo = -1;
    int piece_hi = -1;
    double piece_base = 0;
    double piece_per_row = 0;
  };
  std::vector<Point> points;  // sorted by rows
};

// Exact winner data carried into a table entry.
struct WinData {
  double cost = 0;
  bool auth = false;
  bool est = true;
  uint64_t quote_epoch = 0;
  std::string quote_id;
  Placement prefill;
  Placement decode;
  int rows_per_pass = 0;
  double fixed_ms = 0;    // informational: reproduces the envelope on the interval
  double per_row_ms = 0;  // informational
  // What established this win (for interval compression, never carried over).
  int source = -1;  // point or piece index inside the candidate
};

// Exact cost of one candidate at integer r: valid only where an evaluation
// or a covering proven piece exists. Ties across a candidate's own pieces
// keep the earliest piece in input order.
bool model_cost_at(const ExactModel& m, int r, WinData* w) {
  bool found = false;
  WinData best;
  int best_source = -1;
  for (size_t i = 0; i < m.points.size(); ++i) {
    const auto& p = m.points[i];
    double cost = 0;
    bool ok = false;
    if (p.piece_lo < 0) {
      if (p.rows == r) {
        cost = p.whole;
        ok = true;
      }
    } else if (p.piece_lo <= r && r <= p.piece_hi) {
      cost = p.piece_base + p.piece_per_row * double(r);
      ok = true;
    }
    if (!ok || !std::isfinite(cost)) continue;
    if (!found || cost < best.cost) {
      found = true;
      best_source = int(i);
      best.cost = cost;
      best.auth = p.authorized;
      best.est = p.has_estimates;
      best.quote_epoch = p.quote_epoch;
      best.quote_id = p.quote_id;
      best.prefill = p.prefill;
      best.decode = p.decode;
      best.rows_per_pass = p.rows_per_pass;
      best.fixed_ms = p.piece_lo < 0 ? p.whole : p.piece_base;
      best.per_row_ms = p.piece_lo < 0 ? 0 : p.piece_per_row;
    }
  }
  if (!found) return false;
  *w = best;
  w->source = best_source;
  return true;
}

struct IntervalWin {
  int lo = 0, hi = 0;
  int cand = -1;
  int source = -1;
  bool auth = false;
  bool est = true;
  WinData data;
};

// Exact lower envelope over [lo, hi]: every integer r evaluates every
// candidate valid there, so every strict interior winner survives. Exact
// ties keep the earliest candidate in input order (deterministic).
std::vector<IntervalWin> lower_envelope(const std::vector<ExactModel>& models, int lo, int hi) {
  struct Winner {
    int cand = -1;
    WinData data;
  };
  std::vector<Winner> winners;
  winners.reserve(size_t(hi - lo + 1));
  for (int r = lo; r <= hi; ++r) {
    Winner w;
    for (size_t i = 0; i < models.size(); ++i) {
      WinData d;
      if (!model_cost_at(models[i], r, &d)) continue;
      if (w.cand < 0 || d.cost < w.data.cost ||
          (d.cost == w.data.cost && models[i].candidate_id < models[size_t(w.cand)].candidate_id)) {
        w.cand = int(i);
        w.data = d;
      }
    }
    if (w.cand < 0) {
      winners.push_back({-1, {}});
      continue;  // uncovered: pick refuses here, never extrapolates
    }
    winners.push_back(w);
  }
  // Compress into maximal exact winner intervals (same winner, same source,
  // same authorization and estimates).
  std::vector<IntervalWin> intervals;
  for (int r = lo; r <= hi; ++r) {
    const Winner& w = winners[size_t(r - lo)];
    if (w.cand < 0) continue;
    if (!intervals.empty() && intervals.back().cand == w.cand && intervals.back().source == w.data.source &&
        intervals.back().auth == w.data.auth && intervals.back().est == w.data.est) {
      intervals.back().hi = r;
    } else {
      IntervalWin iv;
      iv.lo = r;
      iv.hi = r;
      iv.cand = w.cand;
      iv.source = w.data.source;
      iv.auth = w.data.auth;
      iv.est = w.data.est;
      iv.data = w.data;
      intervals.push_back(iv);
    }
  }
  return intervals;
}

struct RawBucket {
  int lo = 0, hi = 0;
};

void subdivide_buckets(std::vector<RawBucket>* raw, const std::vector<IntervalWin>& intervals) {
  auto pieces_in = [&](int lo, int hi) {
    int n = 0;
    for (const auto& iv : intervals) {
      if (iv.hi >= lo && iv.lo <= hi) n++;
    }
    return n;
  };
  // Subdivide UNTIL every bucket holds at most 4 exact pieces.
  for (size_t i = 0; i < raw->size(); ++i) {
    while (pieces_in((*raw)[i].lo, (*raw)[i].hi) > 4 && (*raw)[i].lo < (*raw)[i].hi) {
      const int mid = (*raw)[i].lo + ((*raw)[i].hi - (*raw)[i].lo) / 2;
      raw->push_back({mid + 1, (*raw)[i].hi});
      (*raw)[i].hi = mid;
    }
  }
  std::sort(raw->begin(), raw->end(), [](const RawBucket& a, const RawBucket& b) { return a.lo < b.lo; });
}

BestCandidateTable assemble_table(const std::vector<ExactModel>& models, const std::vector<IntervalWin>& intervals,
                                  const RankInputs& in, int bucket_rows, int min_prompt_rows, int max_prompt_rows,
                                  uint64_t epoch) {
  BestCandidateTable t;
  t.speed_table_version = in.speed.version;
  t.has_current_placement = in.has_current_placement;
  t.current_placement = in.current_placement;
  t.request_work = in.request_work;
  t.speed_limits = in.speed_limits;
  t.cpu_threads = in.cpu_threads;
  t.min_prompt_rows = min_prompt_rows;
  t.max_prompt_rows = max_prompt_rows;
  t.bucket_rows = std::max(1, bucket_rows);
  t.quote_epoch = epoch;
  if (intervals.empty()) {
    t.valid = false;
    return t;
  }
  std::vector<RawBucket> raw;
  for (int lo = min_prompt_rows; lo <= max_prompt_rows; lo += t.bucket_rows) {
    raw.push_back({lo, std::min(lo + t.bucket_rows - 1, max_prompt_rows)});
  }
  subdivide_buckets(&raw, intervals);
  for (const auto& rb : raw) {
    BestCandidateTable::Bucket bucket;
    bucket.prompt_lo = rb.lo;
    bucket.prompt_hi = rb.hi;
    for (const auto& iv : intervals) {
      if (iv.hi < rb.lo || iv.lo > rb.hi) continue;
      const ExactModel& m = models[size_t(iv.cand)];
      BestCandidateTable::Entry e;
      e.candidate_id = m.candidate_id;
      e.quote_epoch = iv.data.quote_epoch;
      e.quote_id = iv.data.quote_id;
      e.prefill = iv.data.prefill;
      e.decode = iv.data.decode;
      e.rows_per_pass = iv.data.rows_per_pass;
      e.fixed_ms = iv.data.fixed_ms;
      e.per_row_ms = iv.data.per_row_ms;
      e.prompt_lo = std::max(iv.lo, rb.lo);
      e.prompt_hi = std::min(iv.hi, rb.hi);
      e.has_estimates = iv.est;
      e.authorized_for_execution = iv.auth;
      bucket.entries.push_back(std::move(e));
    }
    if (bucket.entries.size() > 4) {
      t.valid = false;  // subdivision failed to bound the bucket: never serve a partial envelope
      return t;
    }
    t.buckets.push_back(std::move(bucket));
  }
  t.valid = !t.buckets.empty();
  return t;
}

}  // namespace

BestCandidateTable build_best_candidate_table_runs(const std::vector<RankedRun>& runs, const RankInputs& in,
                                                  int bucket_rows) {
  BestCandidateTable t;
  if (runs.empty()) {
    t.valid = false;
    return t;
  }
  // The quote epoch binds every executed edge: one table per epoch. EVERY
  // entry entering the table must share the EXACT same quote_epoch > 0, and
  // every quote_id must be non-empty (distinct per-run quote_ids are kept
  // per evaluation): mixed epochs or epoch == 0 invalidate the table.
  // Each run is bound to its originating input key (cpu_threads, hardware,
  // speed version, gates, workload remainder, current placement) and quote
  // authority at ranking time: mismatched runs are refused rather than
  // relabeled with the builder's key.
  uint64_t epoch = 0;
  bool first = true;
  int min_prompt_rows = 0, max_prompt_rows = 0;
  bool have_rows = false;
  for (const auto& run : runs) {
    if (run.prompt_rows < 0) {
      t.valid = false;
      return t;
    }
    // Verify the run's originating key against the builder's inputs (except
    // prompt_rows, which is per-run). A mismatch invalidates the table.
    if (run.cpu_threads != in.cpu_threads || run.speed_table_version != in.speed.version ||
        !(run.speed_limits == in.speed_limits) || run.has_current_placement != in.has_current_placement ||
        (run.has_current_placement && !(run.current_placement == in.current_placement)) ||
        !(run.request_work.reused_prefix == in.request_work.reused_prefix &&
          run.request_work.remaining_decode_tokens == in.request_work.remaining_decode_tokens &&
          run.request_work.decode_rows == in.request_work.decode_rows &&
          run.request_work.tokens_per_round == in.request_work.tokens_per_round)) {
      t.valid = false;
      return t;
    }
    if (!have_rows) {
      min_prompt_rows = max_prompt_rows = run.prompt_rows;
      have_rows = true;
    } else {
      min_prompt_rows = std::min(min_prompt_rows, run.prompt_rows);
      max_prompt_rows = std::max(max_prompt_rows, run.prompt_rows);
    }
    for (const auto& c : run.ranked) {
      if (c.quote_epoch == 0 || c.quote_id.empty()) {
        t.valid = false;
        return t;
      }
      // Verify the ranked candidate's own originating key matches both the run
      // and the builder inputs (prevents relabeling via RankedRun).
      if (c.cpu_threads <= 0 || c.cpu_threads != run.cpu_threads || c.speed_table_version != run.speed_table_version ||
          !(c.speed_limits == run.speed_limits) || c.has_current_placement != run.has_current_placement ||
          (c.has_current_placement && !(c.current_placement == run.current_placement)) ||
          !(c.request_work.prompt_rows == run.prompt_rows &&
            c.request_work.reused_prefix == run.request_work.reused_prefix &&
            c.request_work.remaining_decode_tokens == run.request_work.remaining_decode_tokens &&
            c.request_work.decode_rows == run.request_work.decode_rows &&
            c.request_work.tokens_per_round == run.request_work.tokens_per_round)) {
        t.valid = false;
        return t;
      }
      if (first) {
        epoch = c.quote_epoch;
        first = false;
      } else if (c.quote_epoch != epoch) {
        t.valid = false;
        return t;
      }
    }
  }
  if (first) {
    t.valid = false;
    return t;
  }
  // Exact evaluations only: one point per (candidate, run) at the run's own
  // prompt_rows, with that run's own quote_id, authorization, and estimates.
  // Nothing interpolates between runs; unevaluated lengths stay uncovered
  // and pick refuses them.
  std::vector<ExactModel> models;
  auto model_for = [&](const std::string& id) -> ExactModel* {
    for (auto& m : models) {
      if (m.candidate_id == id) return &m;
    }
    return nullptr;
  };
  for (const auto& run : runs) {
    for (const auto& c : run.ranked) {
      if (!c.whole_ms || !c.prefill_ms) continue;
      if (!std::isfinite(*c.whole_ms)) continue;
      ExactModel* m = model_for(c.candidate_id);
      if (!m) {
        models.push_back({});
        m = &models.back();
        m->candidate_id = c.candidate_id;
      }
      ExactModel::Point p;
      p.rows = run.prompt_rows;
      p.whole = *c.whole_ms;
      p.authorized = c.authorized_for_execution;
      p.has_estimates = c.has_estimates;
      p.quote_epoch = c.quote_epoch;
      p.quote_id = c.quote_id;
      p.prefill = c.prefill;
      p.decode = c.decode;
      p.rows_per_pass = c.rows_per_pass;
      p.piece_lo = -1;
      // One point per run per candidate (cheapest whole_ms wins a rerun).
      bool dup = false;
      for (auto& q : m->points) {
        if (q.rows == p.rows) {
          dup = true;
          if (p.whole < q.whole) q = p;
          break;
        }
      }
      if (!dup) m->points.push_back(p);
    }
  }
  if (models.empty()) {
    t.valid = false;
    return t;
  }
  for (auto& m : models) {
    std::stable_sort(m.points.begin(), m.points.end(),
                     [](const ExactModel::Point& a, const ExactModel::Point& b) { return a.rows < b.rows; });
  }
  const std::vector<IntervalWin> intervals = lower_envelope(models, min_prompt_rows, max_prompt_rows);
  return assemble_table(models, intervals, in, bucket_rows, min_prompt_rows, max_prompt_rows, epoch);
}

BestCandidateTable build_best_candidate_table(const std::vector<OffloadCandidate>& ranked, const RankInputs& in,
                                              int bucket_rows) {
  // Read the originating key directly from the ranked results (never relabel
  // from `in`): build_best_candidate_table_runs then verifies both the
  // candidates' originating keys and `in` and refuses any mismatch.
  if (ranked.empty()) {
    BestCandidateTable t;
    t.valid = false;
    return t;
  }
  RankedRun run;
  run.prompt_rows = ranked.front().request_work.prompt_rows;
  run.ranked = ranked;
  run.cpu_threads = ranked.front().cpu_threads;
  run.speed_table_version = ranked.front().speed_table_version;
  run.speed_limits = ranked.front().speed_limits;
  run.request_work = ranked.front().request_work;
  run.current_placement = ranked.front().current_placement;
  run.has_current_placement = ranked.front().has_current_placement;
  return build_best_candidate_table_runs({run}, in, bucket_rows);
}

BestCandidateTable build_best_candidate_table_pieces(const std::vector<CandidateCostPiece>& pieces,
                                                     const RankInputs& in, int bucket_rows, int min_prompt_rows,
                                                     int max_prompt_rows) {
  BestCandidateTable t;
  if (pieces.empty() || max_prompt_rows < min_prompt_rows || min_prompt_rows < 0) {
    t.valid = false;
    return t;
  }
  // Uniform epoch across every piece; every quote_id non-empty. Each piece is
  // bound to its originating input key at ranking time: mismatched pieces are
  // refused rather than relabeled.
  uint64_t epoch = 0;
  bool first = true;
  for (const auto& pc : pieces) {
    if (pc.quote_epoch == 0 || pc.quote_id.empty() || pc.prompt_hi < pc.prompt_lo) {
      t.valid = false;
      return t;
    }
    if (pc.cpu_threads != in.cpu_threads || pc.speed_table_version != in.speed.version ||
        !(pc.speed_limits == in.speed_limits) || pc.has_current_placement != in.has_current_placement ||
        (pc.has_current_placement && !(pc.current_placement == in.current_placement)) ||
        !(pc.request_work.reused_prefix == in.request_work.reused_prefix &&
          pc.request_work.remaining_decode_tokens == in.request_work.remaining_decode_tokens &&
          pc.request_work.decode_rows == in.request_work.decode_rows &&
          pc.request_work.tokens_per_round == in.request_work.tokens_per_round)) {
      t.valid = false;
      return t;
    }
    if (first) {
      epoch = pc.quote_epoch;
      first = false;
    } else if (pc.quote_epoch != epoch) {
      t.valid = false;
      return t;
    }
  }
  // Each proven linear piece covers exactly its own [prompt_lo, prompt_hi]:
  // never extrapolated, never dropped, never bleeding authorization.
  std::vector<ExactModel> models;
  auto model_for = [&](const std::string& id) -> ExactModel* {
    for (auto& m : models) {
      if (m.candidate_id == id) return &m;
    }
    return nullptr;
  };
  for (const auto& pc : pieces) {
    ExactModel* m = model_for(pc.candidate_id);
    if (!m) {
      models.push_back({});
      m = &models.back();
      m->candidate_id = pc.candidate_id;
    }
    ExactModel::Point p;
    p.rows = pc.prompt_lo;
    p.whole = pc.base_ms + pc.per_row_ms * double(pc.prompt_lo);
    p.authorized = pc.authorized_for_execution;
    p.has_estimates = pc.has_estimates;
    p.quote_epoch = pc.quote_epoch;
    p.quote_id = pc.quote_id;
    p.prefill = pc.prefill;
    p.decode = pc.decode;
    p.rows_per_pass = pc.rows_per_pass;
    p.piece_lo = pc.prompt_lo;
    p.piece_hi = pc.prompt_hi;
    p.piece_base = pc.base_ms;
    p.piece_per_row = pc.per_row_ms;
    m->points.push_back(p);
  }
  for (auto& m : models) {
    std::stable_sort(m.points.begin(), m.points.end(),
                     [](const ExactModel::Point& a, const ExactModel::Point& b) { return a.rows < b.rows; });
  }
  const std::vector<IntervalWin> intervals = lower_envelope(models, min_prompt_rows, max_prompt_rows);
  return assemble_table(models, intervals, in, bucket_rows, min_prompt_rows, max_prompt_rows, epoch);
}
PickResult pick_candidate(const BestCandidateTable& table, const PickQuery& q) noexcept {
  PickResult out;
  out.steps_taken = 1;
  if (!table.valid) {
    out.reason = "empty table";
    return out;
  }
  // The full key: speed version, hardware (uniform rates), epoch,
  // cpu_threads, placement, workload remainder, ALL THREE gates, and the
  // exact prompt range. A lower floor, a different pool/hardware, or an
  // out-of-range prompt never reuses the table. Fixed steps, no allocation.
  if (q.speed_table_version != table.speed_table_version) {
    out.reason = "stale speed table version";
    return out;
  }
  out.steps_taken++;
  if (q.quote_epoch != table.quote_epoch) {
    out.reason = "stale quote epoch";
    return out;
  }
  out.steps_taken++;
  if (q.cpu_threads != table.cpu_threads) {
    out.reason = "cpu_threads changed";
    return out;
  }
  out.steps_taken++;
  if (q.has_current_placement != table.has_current_placement) {
    out.reason = "current placement changed";
    return out;
  }
  out.steps_taken++;
  if (q.has_current_placement && !(q.current_placement == table.current_placement)) {
    out.reason = "current placement changed";
    return out;
  }
  out.steps_taken++;
  if (!(q.request_work.reused_prefix == table.request_work.reused_prefix &&
        q.request_work.remaining_decode_tokens == table.request_work.remaining_decode_tokens &&
        q.request_work.decode_rows == table.request_work.decode_rows &&
        q.request_work.tokens_per_round == table.request_work.tokens_per_round)) {
    out.reason = "workload changed";
    return out;
  }
  out.steps_taken++;
  if (!(q.speed_limits == table.speed_limits)) {
    out.reason = "gates changed";
    return out;
  }
  out.steps_taken++;
  if (table.buckets.empty() || q.request_work.prompt_rows < table.min_prompt_rows ||
      q.request_work.prompt_rows > table.max_prompt_rows) {
    out.reason = "prompt_rows outside table range";
    return out;
  }
  // Binary search over the bucket partition: bounded, no full scan.
  size_t lo = 0, hi = table.buckets.size();
  int found = -1;
  while (lo < hi) {
    out.steps_taken++;
    if (out.steps_taken > kPickMaxSteps) {
      out.reason = "lookup step bound exceeded";
      return out;
    }
    const size_t mid = lo + (hi - lo) / 2;
    const auto& b = table.buckets[mid];
    if (q.request_work.prompt_rows < b.prompt_lo) {
      hi = mid;
    } else if (q.request_work.prompt_rows > b.prompt_hi) {
      lo = mid + 1;
    } else {
      found = int(mid);
      break;
    }
  }
  if (found < 0) {
    out.reason = "no bucket for this workload";
    return out;
  }
  const auto& bucket = table.buckets[size_t(found)];
  int best = -1;
  for (size_t i = 0; i < bucket.entries.size(); ++i) {
    const auto& e = bucket.entries[i];
    out.steps_taken++;
    if (out.steps_taken > kPickMaxSteps) {
      out.reason = "lookup step bound exceeded";
      out.bucket = -1;
      out.entry = -1;
      return out;
    }
    if (e.prompt_lo <= q.request_work.prompt_rows && q.request_work.prompt_rows <= e.prompt_hi) {
      best = int(i);
      break;
    }
  }
  if (best < 0) {
    out.reason = "no bucket for this workload";
    return out;
  }
  out.valid = true;
  out.reason = "";
  out.bucket = found;
  out.entry = best;
  out.quote_epoch = bucket.entries[size_t(best)].quote_epoch;
  out.quote_id = bucket.entries[size_t(best)].quote_id;
  return out;
}

const BestCandidateTable::Entry* picked_candidate(const BestCandidateTable& table, const PickResult& r) noexcept {
  if (!r.valid || r.bucket < 0 || r.entry < 0) return nullptr;
  if (size_t(r.bucket) >= table.buckets.size()) return nullptr;
  const auto& bucket = table.buckets[size_t(r.bucket)];
  if (size_t(r.entry) >= bucket.entries.size()) return nullptr;
  return &bucket.entries[size_t(r.entry)];
}

}  // namespace flyx::plan
