// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 stage scheduling (2D offload): definitions. See stage_schedule.h.
#include "core/plan/stage_schedule.h"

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

}  // namespace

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
    using PhysDevice = interfaces::WorkStage::Device;
    double phys_h2d = 0, phys_d2h = 0;
    for (const auto& it : g.items) {
      if (it.stage->device == PhysDevice::pcie_h2d && it.stage->bytes > 0)
        phys_h2d += physical_min_transfer_ms(it.stage->bytes, *peaks);
      else if (it.stage->device == PhysDevice::pcie_d2h && it.stage->bytes > 0)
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

}  // namespace flyx::plan
