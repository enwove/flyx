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

// Exact executable scope only: a block/wall MeasuredStageSample matches ONLY
// its single exact observed point (`observed_*` where specified on a declared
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

std::string stage_scope_text(const interfaces::WorkStage& st, int cpu_threads, double axis) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "%s/%s/%d/t%d @ %.6g", st.kernel.c_str(), device_name(st.device),
                int(st.precision), cpu_threads, axis);
  return buf;
}

std::string unmeasured_scope_reason(const interfaces::WorkStage& st, int layer, WorkPhase phase,
                                    const std::string& pkey, int cpu_threads, const char* detail = nullptr) {  std::string msg = "unmeasured scope: stage=" + st.stage_id + ", layer=" + std::to_string(layer) +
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
// (Varies::bytes, scoped by direction and host memory class) or measured disk
// / shared RAM rates, plus measured fixed costs.
// Non-exact transfer sizes use the two-rule conservative bound (never tagged as
// exact "measured"). Unmeasured or contradicted rate/series refuses with scope
// named.
std::optional<double> price_transfer_stage(const interfaces::WorkStage& stage, const SpeedTable& speed,
                                           const std::vector<LogicalMeasurementSeries>& series_index,
                                           const TimeSource* time_source, int layer, WorkPhase phase,
                                           std::string* fail, bool collect_basis = true,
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
  const HostMemoryClass mem_class = stage.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  auto lookup_transfer = [&](Device dev, HostMemoryClass mc, bool* phys_violation_out) -> TransferLookupResult {
    if (time_source != nullptr) {
      const TransferBound b = (dev == Device::pcie_h2d || dev == Device::pcie_d2h)
                                  ? time_source->pcie_transfer_ms(dev, mc, bytes, collect_basis, diffs_out, scope, cid,
                                                                  pass_pos, &stage.stage_id, peaks)
                                  : time_source->transfer_ms(dev, mc, bytes, collect_basis, diffs_out, scope, cid,
                                                             pass_pos, &stage.stage_id, peaks);
      TransferLookupResult r;
      r.has_series = b.has_series;
      r.found = b.ok;
      r.is_bound = b.is_bound;
      r.ms = b.ms;
      r.noise_ms = b.noise_ms;
      r.linear_interp_ms = b.linear_interp_ms;
      if (collect_basis) r.bound_from_samples = b.basis;
      r.sample_count = b.sample_count;
      r.physical_violation = b.physical_violation;
      r.seg_w_lo = b.seg_w_lo;
      r.seg_w_hi = b.seg_w_hi;
      if (phys_violation_out) *phys_violation_out = b.physical_violation;
      return r;
    }
    const std::string diff_scope = scope ? *scope : phase_name(phase);
    const std::string diff_cid = cid ? *cid : "";
    return resolve_transfer_work_bound(series_index, dev, mc, bytes, diffs_out, diff_scope, diff_cid, pass_pos,
                                       stage.stage_id, peaks, phys_violation_out, collect_basis);
  };
  switch (stage.device) {
    case Device::pcie_h2d:
    case Device::pcie_d2h: {
      if (bytes > 0) {
        const bool h2d = (stage.device == Device::pcie_h2d);
        bool phys_violation = false;
        const TransferLookupResult tb = lookup_transfer(stage.device, mem_class, &phys_violation);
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
                    ", phase=" + phase_name(phase);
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
          if (transfer_bound_out) transfer_bound_out->noise_ms += std::max(0.0, speed.copy_start_ms.spread_ms);
        }
      }
      break;
    }
    case Device::disk: {
      if (bytes > 0) {
        const TransferLookupResult tb = lookup_transfer(Device::disk, HostMemoryClass::pinned, nullptr);
        if (tb.found) {
          if (transfer_bound_out) *transfer_bound_out = tb;
          ms += tb.ms;
        } else if (tb.has_series) {
          if (fail) {
            *fail = "unmeasured scope: transfer disk (bytes=" + fmt_scope_num(bytes) + "), stage=" + stage.stage_id +
                    ", layer=" + std::to_string(layer) + ", phase=" + phase_name(phase) +
                    " (no bound in the excluded region)";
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
        const TransferLookupResult tb = lookup_transfer(Device::host_ram_stage, mem_class, nullptr);
        if (tb.found) {
          if (transfer_bound_out) *transfer_bound_out = tb;
          ms += tb.ms;
        } else if (tb.has_series) {
          if (fail) {
            *fail = "unmeasured scope: transfer host_ram_stage (" +
                    std::string(stage.pinned_host ? "pinned" : "pageable") + ", bytes=" + fmt_scope_num(bytes) +
                    "), stage=" + stage.stage_id + ", layer=" + std::to_string(layer) +
                    ", phase=" + phase_name(phase) + " (no bound in the excluded region)";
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
    if (transfer_bound_out) transfer_bound_out->noise_ms += std::max(0.0, speed.sync_ms.spread_ms);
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
                             const std::vector<LogicalMeasurementSeries>& series_index,
                             const TimeSource* time_source) {
  using Device = interfaces::WorkStage::Device;
  const double bytes = stage.bytes;
  if (!(bytes >= 0) || !std::isfinite(bytes)) return 0.0;
  double floor = 0.0;
  const HostMemoryClass mem_class = stage.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  auto lookup_floor = [&](Device dev, HostMemoryClass mc, double* ms_out) -> bool {
    if (time_source != nullptr) {
      const TransferBound b = (dev == Device::pcie_h2d || dev == Device::pcie_d2h)
                                  ? time_source->pcie_transfer_ms(dev, mc, bytes, /*collect_basis=*/false)
                                  : time_source->transfer_ms(dev, mc, bytes, /*collect_basis=*/false);
      if (!b.ok) return false;
      *ms_out = b.ms;
      return true;
    }
    const TransferLookupResult tb =
        resolve_transfer_work_bound(series_index, dev, mc, bytes, nullptr, "", "", std::nullopt, stage.stage_id,
                                    nullptr, nullptr, /*build_basis=*/false);
    if (!tb.found) return false;
    *ms_out = tb.ms;
    return true;
  };
  switch (stage.device) {
    case Device::pcie_h2d:
    case Device::pcie_d2h: {
      if (bytes > 0) {
        double tms = 0;
        if (!lookup_floor(stage.device, mem_class, &tms)) return 0.0;
        floor += tms;
        if (stage.needs_copy_start && is_measured_fixed_cost(speed.copy_start_ms)) {
          floor += speed.copy_start_ms.value;
        }
      }
      break;
    }
    case Device::disk: {
      if (bytes > 0) {
        double tms = 0;
        if (lookup_floor(Device::disk, HostMemoryClass::pinned, &tms)) {
          floor += tms;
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
        double tms = 0;
        if (lookup_floor(Device::host_ram_stage, mem_class, &tms)) {
          floor += tms;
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
      return price_transfer_stage(stage, speed, series_index, nullptr, -1, WorkPhase::prefill, nullptr);
  }
  return std::nullopt;
}

using Item = ScheduleScratch::Item;
using ItemKey = ScheduleScratch::ItemKey;
using RamInterval = ScheduleScratch::RamInterval;
using WholeMatch = ScheduleScratch::WholeMatch;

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

bool is_measured_time_diff(double formula_ms, double measured_max_ms, double measured_min_ms, int sample_count) {
  if (!(formula_ms > 0) || !(measured_max_ms > 0)) return false;
  if (sample_count < 2) return true;  // emits ratio-only entry with has_enough_samples = false
  return formula_ms < measured_min_ms - 1e-12 || formula_ms > measured_max_ms + 1e-12;
}

void emit_measured_time_diff(std::vector<MeasuredTimeDiff>* out, const std::string& scope,
                             const std::string& cid, std::optional<int> pos, const std::string& stage,
                             double formula_ms, double measured_max_ms, double measured_min_ms, int sample_count) {
  if (!out || !is_measured_time_diff(formula_ms, measured_max_ms, measured_min_ms, sample_count)) return;
  MeasuredTimeDiff d;
  d.compared_with = MeasuredTimeDiff::ComparedWith::formula;
  d.scope = scope;
  d.candidate_id = cid;
  d.pass_pos = pos;
  d.stage_id = stage;
  d.formula_ms = formula_ms;
  d.measured_ms = measured_max_ms;
  d.ratio = measured_max_ms / formula_ms;
  d.spread_ms = measured_max_ms >= measured_min_ms ? measured_max_ms - measured_min_ms : 0.0;
  d.sample_count = sample_count;
  d.has_enough_samples = sample_count >= 2;
  out->push_back(std::move(d));
}

struct ScheduleResult {
  bool ok = false;
  std::string fail;
  double ms = 0;
  double noise_ms = 0;
};

struct Scheduler {
  const SpeedTable* speed = nullptr;
  const std::vector<LogicalMeasurementSeries>* series_index = nullptr;
  const TimeSource* time_source = nullptr;
  const DiagnosticPeakRates* peaks = nullptr;
  const std::string* candidate_id = nullptr;
  const std::string* scope = nullptr;
  const std::string* pkey = nullptr;
  WorkPhase phase = WorkPhase::prefill;
  int cpu_threads = 1;
  int total_rows = 0;
  int phase_ctx = 0;
  bool vertical = false;
  int last_chunk = 0;
  bool collect_bounds = false;
  std::vector<MeasuredTimeDiff>* measured_time_diffs = nullptr;
  bool ram_shared = true;
  double ram_bandwidth = 0;
  bool has_pruned_gap = false;
  double pruned_gap_lo = 0.0;
  double pruned_gap_hi = 0.0;
  bool* watermark_breached = nullptr;
  bool* breached_dev = nullptr;
  double* breach_start = nullptr;
  double* breach_bytes = nullptr;

  double t_gpu = 0, t_h2d = 0, t_d2h = 0, t_disk = 0, t_host = 0, t_cpu = 0, t_ram = 0;
  double total_noise_ms = 0;
  size_t max_ram_intervals = 0;
  ScheduleScratch* s = nullptr;
  std::vector<StageTimeBound> stage_time_bounds;
  // Optional affine-probe recording (zero-alloc into ScheduleScratch::affine_a/b).
  std::vector<ScheduleScratch::StageSeg>* record_affine = nullptr;
  uint64_t argmax_hash = 14695981039346656037ull;
  bool all_started_ge_0 = true;
  bool any_waited_buf = false;
  bool any_ram_contention = false;

  void hash_mix(uint64_t v) {
    argmax_hash ^= v;
    argmax_hash *= 1099511628211ull;
  }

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

  static double stage_ram_bytes(const interfaces::WorkStage& st) {
    if (st.device == interfaces::WorkStage::Device::cpu && !st.cpu_items.empty() && !(st.bytes > 0)) {
      double t = 0;
      for (const auto& item : st.cpu_items) t += item.bytes;
      return t;
    }
    return st.bytes;
  }

  static void ram_insert_coalesced(std::vector<ScheduleScratch::RamInterval>& ram_used,
                                   double seg_start, double seg_end, double add_rate) {
    if (!(seg_end > seg_start + 1e-12) || !(add_rate > 0.0)) return;
    // Maintain canonical sorted, disjoint, coalesced step function of occupied
    // RAM bandwidth: contiguous equal-rate passes collapse to 1 interval in-place!
    // By construction of ram_commit's next_event, (seg_start, seg_end) either
    // lies completely inside ONE existing interval or completely inside a gap.
    constexpr double kEps = 1e-9;
    size_t pos = 0;
    while (pos < ram_used.size() && ram_used[pos].end <= seg_start + kEps) ++pos;
    if (pos < ram_used.size() && ram_used[pos].start <= seg_start + kEps &&
        seg_end <= ram_used[pos].end + kEps) {
      // Strictly inside ram_used[pos]: split into up to 3 pieces and add add_rate to middle.
      const auto orig = ram_used[pos];
      const bool has_left = (seg_start > orig.start + kEps);
      const bool has_right = (seg_end < orig.end - kEps);
      if (!has_left && !has_right) {
        ram_used[pos].rate = orig.rate + add_rate;
      } else if (has_left && !has_right) {
        ram_used[pos].end = seg_start;
        ram_used.insert(ram_used.begin() + ptrdiff_t(pos + 1), {seg_start, orig.end, orig.rate + add_rate});
      } else if (!has_left && has_right) {
        ram_used[pos].end = seg_end;
        ram_used[pos].rate = orig.rate + add_rate;
        ram_used.insert(ram_used.begin() + ptrdiff_t(pos + 1), {seg_end, orig.end, orig.rate});
      } else {
        ram_used[pos].end = seg_start;
        ram_used.insert(ram_used.begin() + ptrdiff_t(pos + 1), {seg_start, seg_end, orig.rate + add_rate});
        ram_used.insert(ram_used.begin() + ptrdiff_t(pos + 2), {seg_end, orig.end, orig.rate});
      }
    } else {
      // Disjoint gap before ram_used[pos] (or after end): try direct in-place coalesce first!
      const bool touch_left =
          (pos > 0 && std::fabs(ram_used[pos - 1].end - seg_start) <= kEps &&
           std::fabs(ram_used[pos - 1].rate - add_rate) <= kEps * std::max(1.0, add_rate));
      const bool touch_right =
          (pos < ram_used.size() && std::fabs(seg_end - ram_used[pos].start) <= kEps &&
           std::fabs(ram_used[pos].rate - add_rate) <= kEps * std::max(1.0, add_rate));
      if (touch_left && touch_right) {
        ram_used[pos - 1].end = ram_used[pos].end;
        ram_used.erase(ram_used.begin() + ptrdiff_t(pos));
        return;
      }
      if (touch_left) {
        ram_used[pos - 1].end = seg_end;
        return;
      }
      if (touch_right) {
        ram_used[pos].start = seg_start;
        return;
      }
      ram_used.insert(ram_used.begin() + ptrdiff_t(pos), {seg_start, seg_end, add_rate});
    }
    // Local coalesce pass around `pos` so touching equal-rate neighbors always merge.
    size_t lo = (pos > 0) ? (pos - 1) : 0;
    size_t hi = std::min(ram_used.size(), pos + 4);
    for (size_t i = lo; i + 1 < hi && i + 1 < ram_used.size();) {
      if (std::fabs(ram_used[i].end - ram_used[i + 1].start) <= kEps &&
          std::fabs(ram_used[i].rate - ram_used[i + 1].rate) <= kEps * std::max(1.0, ram_used[i].rate)) {
        ram_used[i].end = ram_used[i + 1].end;
        ram_used.erase(ram_used.begin() + ptrdiff_t(i + 1));
        if (hi > 0) --hi;
      } else {
        ++i;
      }
    }
  }

  double ram_commit(double t0, double ram_bytes, double dur_nominal) {
    auto& ram_used = s->ram_used;
    if (ram_bytes <= 0) return t0;
    if (!(dur_nominal > 0)) {
      double t = t0;
      for (const auto& iv : ram_used) t = std::max(t, iv.end);
      if (t > t0 + 1e-12) any_ram_contention = true;
      return t;
    }
    const double rho = ram_bytes / dur_nominal;
    double cur = t0;
    double remaining = ram_bytes;
    for (int iter = 0; iter < 8 * int(ram_used.size()) + 16 && remaining > 1e-9; ++iter) {
      double used = 0;
      double next_event = std::numeric_limits<double>::infinity();
      for (const auto& iv : ram_used) {
        if (iv.end <= cur + 1e-12) continue;
        if (iv.start <= cur + 1e-12) {
          used += iv.rate;
          next_event = std::min(next_event, iv.end);
        } else {
          next_event = std::min(next_event, iv.start);
          break;  // canonical sorted intervals: no later interval starts earlier
        }
      }
      const double solo_cap = std::min(rho, ram_bandwidth);
      const double effective = std::min(rho, std::max(0.0, ram_bandwidth - used));
      if (used > 1e-12 && effective < solo_cap - 1e-12 * std::max(1.0, solo_cap)) {
        any_ram_contention = true;
      }
      if (record_affine != nullptr) {
        hash_mix(effective < rho - 1e-12 * std::max(1.0, rho) ? 0x9e3779b97f4a7c15ull : 0x517cc1b727220a95ull);
      }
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
      ram_insert_coalesced(ram_used, cur, seg_end, effective);
      max_ram_intervals = std::max(max_ram_intervals, ram_used.size());
      remaining -= effective * dt;
      cur = seg_end;
    }
    return cur;
  }

  int buffer_key(int chunk) const { return vertical ? -1 : chunk; }

  ScheduleResult schedule(bool* has_estimates, bool* all_proven, bool clear_held = true) {
    using Device = interfaces::WorkStage::Device;
    ScheduleResult res;
    const auto& items = s->items;
    const auto& pred_offsets = s->pred_offsets;
    const auto& pred_edges = s->pred_edges;
    const auto& topo = s->topo;
    auto& slot_free = s->slot_free;
    auto& ends = s->ends;
    auto& done = s->done;
    auto& layer_chunk_gpu = s->layer_chunk_gpu;
    auto& held = s->held;
    auto& blocks = s->blocks;
    const auto& node_block = s->node_block;

    ends.assign(items.size(), 0.0);
    done.assign(items.size(), 0);
    layer_chunk_gpu.clear();
    if (clear_held) held.clear();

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
    auto held_find = [&](int layer, int bkey) -> int {
      for (const auto& [l, u, sl] : held) {
        if (l == layer && u == bkey) return sl;
      }
      return -1;
    };
    auto held_set = [&](int layer, int bkey, int sl) {
      for (auto& [l, u, sv] : held) {
        if (l == layer && u == bkey) {
          sv = sl;
          return;
        }
      }
      held.push_back({layer, bkey, sl});
    };
    auto preds_done = [&](const std::vector<int>& nodes) -> bool {
      for (int n : nodes) {
        const int pb = pred_offsets[size_t(n)];
        const int pe = pred_offsets[size_t(n) + 1];
        for (int k = pb; k < pe; ++k) {
          const int p = pred_edges[size_t(k)];
          if (node_block[size_t(p)] == node_block[size_t(n)]) continue;
          if (node_block[size_t(p)] >= 0) {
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
        const int pb = pred_offsets[size_t(n)];
        const int pe = pred_offsets[size_t(n) + 1];
        for (int k = pb; k < pe; ++k) {
          const int dep = pred_edges[size_t(k)];
          if (node_block[size_t(dep)] == b) continue;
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
        slot_free[slot] = start + sample->max_ms;
      }
      {
        bool any_work = false;
        for (int n : wm.nodes) {
          const auto& st = *items[size_t(n)].stage;
          if (st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) any_work = true;
          if (st.device != Device::gpu && st.device != Device::cpu) {
            const double tfloor = transfer_bus_floor_ms(st, *speed, *series_index, time_source);
            if (tfloor > 0 && sample->max_ms < tfloor - 1e-9) {
              if (fail) *fail = "physics contradiction: measured block faster than transfer bus floor";
              return false;
            }
          }
        }
        if (any_work && !(sample->max_ms > 0)) {
          if (fail) *fail = "physics contradiction: measured block reports zero time for nonzero work";
          return false;
        }
        if (total_ram_bytes > 0 && is_measured_transfer_rate(speed->shared_ram_bytes_per_ms)) {
          const double floor_ram = total_ram_bytes / speed->shared_ram_bytes_per_ms.value;
          if (sample->max_ms < floor_ram - 1e-9) {
            if (fail) *fail = "physics contradiction: measured block faster than RAM bus floor";
            return false;
          }
        }
      }
      double end = start + sample->max_ms;
      total_noise_ms += std::max(0.0, sample->max_ms - sample->min_ms);
      resource_advance(sample->device, end);
      for (int d = 0; d < 6; ++d) {
        if (footprint_extra[d] && static_cast<int>(sample->device) != d)
          resource_advance(static_cast<interfaces::WorkStage::Device>(d), end);
      }
      if (!ram_shared && footprint_ram) {
        const double ram_end = ram_commit(start, total_ram_bytes, sample->max_ms);
        end = std::max(end, ram_end);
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
                                  "layer:" + std::to_string(rep.layer), formula_sum, sample->max_ms, sample->min_ms,
                                  sample->sample_count);
        }
      }
      return true;
    };
    auto price_single = [&](int n, bool* est, bool* proven, std::string* fail) -> bool {
      const Item& it = items[size_t(n)];
      const auto& st = *it.stage;
      const int match_rows = it.chunk_rows > 0 ? it.chunk_rows : (it.chunk == -1 ? std::max(1, total_rows) : 1);
      const int clo = it.ctx_lo, chi = it.ctx_hi == it.ctx_lo ? it.ctx_lo + 1 : it.ctx_hi;
      const double w = stage_work(st);
      double dur = 0;
      double st_noise = 0;
      double st_seg_lo = 0, st_seg_hi = 0;
      int st_seg_tag = 0;
      if (!(w > 0) && (st.device == Device::gpu || st.device == Device::cpu)) {
        if (st.needs_sync) {
          if (!is_measured_fixed_cost(speed->sync_ms)) {
            *fail = "unmeasured scope: fixed cost sync_ms, stage=" + st.stage_id +
                    ", layer=" + std::to_string(it.layer) + ", phase=" + phase_name(phase);
            return false;
          }
          dur = speed->sync_ms.value;
          st_noise = std::max(0.0, speed->sync_ms.spread_ms);
        }
      } else {
        // Route compute stage lookups through TimeSource::stage_ms when provided
        // (O(log N) scope-indexed, zero heap allocations when !collect_bounds).
        bool wb_found = false;
        double wb_ms = 0;
        double wb_noise_ms = 0;
        double wb_min_ms = 0;
        double wb_linear_ms = 0;
        bool wb_is_bound = false;
        int wb_sample_count = 0;
        double wb_seg_lo = 0, wb_seg_hi = 0;
        int wb_seg_tag = 0;
        std::string wb_basis;
        if (st.device == Device::gpu || st.device == Device::cpu) {
          if (time_source != nullptr) {
            const StageBound sb =
                time_source->stage_ms(st, w, cpu_threads, match_rows, clo, chi, collect_bounds,
                                      measured_time_diffs, scope, candidate_id, it.ctx_lo);
            wb_found = sb.ok;
            wb_ms = sb.ms;
            wb_noise_ms = sb.noise_ms;
            wb_min_ms = sb.min_ms;
            wb_linear_ms = sb.linear_interp_ms;
            wb_is_bound = sb.is_bound;
            wb_sample_count = sb.sample_count;
            wb_seg_lo = sb.seg_w_lo;
            wb_seg_hi = sb.seg_w_hi;
            wb_seg_tag = sb.seg_tag;
            if (collect_bounds) wb_basis = sb.basis;
          } else {
            const WorkBoundResult wb =
                resolve_stage_work_bound(*series_index, st, w, phase, *pkey, it.layer, cpu_threads, match_rows, clo,
                                         chi, measured_time_diffs, *scope, *candidate_id, it.ctx_lo, collect_bounds);
            wb_found = wb.found;
            wb_ms = wb.ms;
            wb_noise_ms = wb.noise_ms;
            wb_min_ms = wb.min_ms;
            wb_linear_ms = wb.linear_interp_ms;
            wb_is_bound = wb.is_bound;
            wb_sample_count = wb.sample_count;
            wb_seg_lo = wb.seg_w_lo;
            wb_seg_hi = wb.seg_w_hi;
            wb_seg_tag = wb.seg_tag;
            if (collect_bounds) wb_basis = wb.bound_from_samples;
          }
        }
        if (wb_found) {
          const double measured_or_bound_ms = wb_ms;
          if ((st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) && !(measured_or_bound_ms > 0)) {
            *fail = "physics contradiction: measured stage reports zero time for nonzero work (stage " + st.stage_id +
                    ", layer " + std::to_string(it.layer) + ")";
            return false;
          }
          if (st.device == Device::cpu && stage_ram_bytes(st) > 0 &&
              is_measured_transfer_rate(speed->shared_ram_bytes_per_ms)) {
            const double ram_floor = stage_ram_bytes(st) / speed->shared_ram_bytes_per_ms.value;
            if (measured_or_bound_ms < ram_floor - 1e-9) {
              *fail = "physics contradiction: measured CPU stage faster than RAM bus floor (stage " + st.stage_id +
                      ", layer " + std::to_string(it.layer) + ")";
              return false;
            }
          }
          if (peaks) {
            if (const std::optional<double> roof = stage_roofline_ms(st, peaks, *speed, *series_index, cpu_threads)) {
              emit_measured_time_diff(measured_time_diffs, *scope, *candidate_id, it.ctx_lo, st.stage_id, *roof,
                                      measured_or_bound_ms, wb_min_ms, wb_sample_count);
            }
          }
          if (wb_sample_count < 2) *est = true;
          if (collect_bounds) {
            StageTimeBound sb;
            sb.stage_id = st.stage_id;
            sb.layer_index = it.layer;
            sb.kernel = st.kernel;
            sb.work = w;
            sb.bound_ms = wb_ms;
            sb.linear_interp_ms = wb_linear_ms;
            sb.bound_from_samples = wb_is_bound ? std::move(wb_basis) : std::string("measured point");
            sb.scope = stage_scope_text(st, cpu_threads, w);
            sb.axis = w;
            stage_time_bounds.push_back(std::move(sb));
          }
          dur = measured_or_bound_ms;
          st_noise = wb_noise_ms;
          st_seg_lo = wb_seg_lo;
          st_seg_hi = wb_seg_hi;
          st_seg_tag = wb_seg_tag;
        } else if (st.device == Device::gpu && st.stage_id == "kv_writeback" && st.kernel.empty() &&
                   !(st.flops > 0)) {
          // GPU KV writeback occurs inline inside the preceding mixer/attention write when no separate kernel is modeled.
          dur = 0.0;
        } else if (st.device == Device::gpu || st.device == Device::cpu) {
          *fail = unmeasured_scope_reason(st, it.layer, phase, *pkey, cpu_threads, nullptr);
          return false;
        } else {
          TransferLookupResult tb;
          const std::optional<double> t = price_transfer_stage(
              st, *speed, *series_index, time_source, it.layer, phase, fail, collect_bounds,
              &tb, measured_time_diffs, scope, candidate_id, it.ctx_lo, peaks);
          if (!t) return false;
          if (tb.has_series && tb.sample_count < 2) *est = true;
          if (collect_bounds) {
            StageTimeBound sb;
            sb.stage_id = st.stage_id;
            sb.layer_index = it.layer;
            sb.kernel = st.kernel;
            sb.work = st.bytes;
            sb.bound_ms = tb.ms;
            sb.linear_interp_ms = tb.linear_interp_ms;
            sb.bound_from_samples = tb.is_bound ? std::move(tb.bound_from_samples) : std::string("measured point");
            sb.scope = stage_scope_text(st, cpu_threads, st.bytes);
            sb.axis = st.bytes;
            stage_time_bounds.push_back(std::move(sb));
          }
          dur = *t;
          st_noise = tb.noise_ms;
          st_seg_lo = tb.seg_w_lo;
          st_seg_hi = tb.seg_w_hi;
          st_seg_tag = tb.found ? (tb.is_bound ? 12 : 11) : 10;
        }
      }
      (void)proven;
      total_noise_ms += st_noise;
      double start = resource_now(st.device);
      uint64_t win_src = 1u + uint64_t(static_cast<int>(st.device));
      if (size_t(n) < s->item_min_start.size() && s->item_min_start[size_t(n)] > start) {
        start = s->item_min_start[size_t(n)];
        win_src = 100u;
      }
      const int pb = pred_offsets[size_t(n)];
      const int pe = pred_offsets[size_t(n) + 1];
      for (int k = pb; k < pe; ++k) {
        const int pred_idx = pred_edges[size_t(k)];
        if (ends[size_t(pred_idx)] > start) {
          start = ends[size_t(pred_idx)];
          win_src = 1000u + uint64_t(pred_idx);
        }
      }
      if (st.waits_for_prev_layer_gpu && it.layer > 0) {
        const double pl_end = layer_chunk_end(it.layer - 1, it.chunk);
        if (pl_end > start) {
          start = pl_end;
          win_src = 2000000u + uint64_t(it.layer);
        }
      }
      int held_slot = -1;
      if (st.waits_for_weight_buffer) {
        if (st.bytes > 0.0 || st.needs_copy_start || !st.depends_on.empty()) any_waited_buf = true;
        const int bkey = buffer_key(it.chunk);
        size_t slot = 0;
        for (size_t i = 1; i < slot_free.size(); ++i) {
          if (slot_free[i] < slot_free[slot]) slot = i;
        }
        if (slot_free[slot] > start) {
          start = slot_free[slot];
          win_src = 3000000u + uint64_t(slot);
        }
        held_set(it.layer, bkey, int(slot));
        held_slot = int(slot);
      }
      if (record_affine != nullptr) {
        if (start < -1e-9) all_started_ge_0 = false;
        record_affine->push_back(ScheduleScratch::StageSeg{w, st_seg_lo, st_seg_hi, st_seg_tag});
        hash_mix(win_src);
        hash_mix(uint64_t(st_seg_tag + 17));
        hash_mix(uint64_t(static_cast<int>(st.device) + 31));
        for (unsigned char ch : st.kernel) hash_mix(uint64_t(ch) + 131u);
      }
      double end = start + dur;
      if (!ram_shared && stage_uses_ram(st.device)) {
        const double rb = stage_ram_bytes(st);
        end = std::max(end, ram_commit(start, rb, dur));
        if (has_pruned_gap && pruned_gap_hi > pruned_gap_lo + 1e-9 &&
            start < pruned_gap_hi - 1e-9 && end > pruned_gap_lo + 1e-9) {
          if (watermark_breached) *watermark_breached = true;
          const int d = static_cast<int>(st.device);
          if (d >= 0 && d < 6) {
            if (breached_dev) {
              if (!breached_dev[d] && breach_start) breach_start[d] = start;
              else if (breach_start) breach_start[d] = std::min(breach_start[d], start);
              breached_dev[d] = true;
            }
            if (breach_bytes) breach_bytes[d] += rb;
          }
        }
      }
      if (st.waits_for_weight_buffer) {
        slot_free[size_t(held_slot)] = end;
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

    if (blocks.empty()) {
      // Fast single-pass topological schedule (O(N), zero heap allocations).
      for (int n : topo) {
        std::string fail;
        if (!price_single(n, has_estimates, all_proven, &fail)) {
          res.fail = std::move(fail);
          return res;
        }
      }
    } else {
      bool progress = true;
      while (progress) {
        progress = false;
        for (size_t b = 0; b < blocks.size(); ++b) {
          if (blocks[b].scheduled) continue;
          if (!preds_done(blocks[b].nodes)) continue;
          std::string bfail;
          if (!schedule_block(int(b), has_estimates, all_proven, &bfail)) {
            res.fail = std::move(bfail);
            return res;
          }
          progress = true;
        }
        for (int n : topo) {
          if (done[size_t(n)] || node_block[size_t(n)] >= 0) continue;
          bool ready = true;
          const int pb = pred_offsets[size_t(n)];
          const int pe = pred_offsets[size_t(n) + 1];
          for (int k = pb; k < pe; ++k) {
            if (!done[size_t(pred_edges[size_t(k)])]) {
              ready = false;
              break;
            }
          }
          if (!ready) continue;
          std::string fail;
          if (!price_single(n, has_estimates, all_proven, &fail)) {
            res.fail = std::move(fail);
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
    }
    double finish = 0;
    size_t finish_idx = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
      if (ends[i] > finish) {
        finish = ends[i];
        finish_idx = i;
      }
    }
    if (record_affine != nullptr) {
      hash_mix(uint64_t(finish_idx + 1));
    }
    res.ok = true;
    res.ms = finish;
    res.noise_ms = total_noise_ms;
    return res;
  }
};

bool sample_covers_layer_stages(const MeasuredStageSample& s, const std::vector<interfaces::WorkStage>& stages,
                                std::vector<int>* matched_out) {
  if (s.covered_stages.size() < 2) return false;
  bool any_work = false;
  for (const auto& st : stages) {
    if (st.bytes > 0 || st.flops > 0) {
      any_work = true;
      break;
    }
  }
  if (any_work && !(s.max_ms > 0)) return false;
  if (matched_out) matched_out->clear();
  for (size_t ci = 0; ci < s.covered_stages.size(); ++ci) {
    const auto& c = s.covered_stages[ci];
    int si = -1;
    for (size_t i = 0; i < stages.size(); ++i) {
      if (stages[i].stage_id == c) {
        si = int(i);
        break;
      }
    }
    if (si < 0 || is_upload_group_stage(stages[size_t(si)])) return false;
    // Duplicate stage-id check without allocating when matched_out == nullptr.
    for (size_t prev = 0; prev < ci; ++prev) {
      if (s.covered_stages[prev] == c) return false;
    }
    if (!s.covered_devices.empty()) {
      if (s.covered_devices.size() != s.covered_stages.size()) return false;
      if (s.covered_devices[ci] != stages[size_t(si)].device) return false;
    } else if (s.device != stages[size_t(si)].device) {
      return false;
    }
    if (!s.covered_kernels.empty()) {
      if (s.covered_kernels.size() != s.covered_stages.size()) return false;
      const std::string& ek = s.covered_kernels[ci];
      const std::string& ak = stages[size_t(si)].kernel;
      if (ek.empty() || ak.empty() || ek != ak) return false;
    } else {
      const std::string& ak = stages[size_t(si)].kernel;
      if (s.kernel.empty() || ak.empty() || ak != s.kernel) return false;
    }
    if (stages[size_t(si)].precision != s.precision) return false;
    if (matched_out) matched_out->push_back(si);
  }
  return true;
}

// ONE shared zero-alloc whole-pass 1-to-1 stage-signature + multiplicity
// coverage matcher used by BOTH formal price_chunks and streaming pre-check.
template <typename ForEachStageFn>
bool whole_pass_sample_covers_items(const MeasuredStageSample& s, ForEachStageFn&& for_each_stage) {
  const size_t want_n = s.covered_stages.size();
  if (want_n == 0) return false;
  if (s.covered_devices.size() != want_n || s.covered_kernels.size() != want_n) return false;
  for (size_t i = 0; i < want_n; ++i) {
    if (s.covered_stages[i].empty() || s.covered_kernels[i].empty()) return false;
  }
  size_t total_items = 0;
  bool all_named = true;
  for_each_stage([&](const interfaces::WorkStage& st) {
    if (st.stage_id.empty() || st.kernel.empty()) {
      all_named = false;
      return false;
    }
    ++total_items;
    return true;
  });
  if (!all_named || total_items != want_n) return false;

  // Exact 1-to-1 multiset bijection with O(1) stack memory and ZERO heap allocs:
  // two multisets of equal cardinality are equal iff every distinct triple
  // (stage_id, device, kernel) in s.covered_* has identical multiplicity in both!
  for (size_t i = 0; i < want_n; ++i) {
    bool seen = false;
    for (size_t prev = 0; prev < i; ++prev) {
      if (s.covered_stages[prev] == s.covered_stages[i] &&
          s.covered_devices[prev] == s.covered_devices[i] &&
          s.covered_kernels[prev] == s.covered_kernels[i]) {
        seen = true;
        break;
      }
    }
    if (seen) continue;
    size_t want_cnt = 0;
    for (size_t j = i; j < want_n; ++j) {
      if (s.covered_stages[j] == s.covered_stages[i] &&
          s.covered_devices[j] == s.covered_devices[i] &&
          s.covered_kernels[j] == s.covered_kernels[i]) {
        ++want_cnt;
      }
    }
    size_t got_cnt = 0;
    for_each_stage([&](const interfaces::WorkStage& st) {
      if (st.stage_id == s.covered_stages[i] && st.device == s.covered_devices[i] &&
          st.kernel == s.covered_kernels[i]) {
        ++got_cnt;
      }
      return true;
    });
    if (got_cnt != want_cnt) return false;
  }
  return true;
}

const MeasuredStageSample* match_whole_layer(const SpeedTable& speed, WorkPhase phase, const std::string& pkey,
                                             int layer, const ChunkView& chunk,
                                             const std::vector<interfaces::WorkStage>& stages,
                                             std::vector<int>* matched_out, int cpu_threads) {
  for (const auto& s : speed.measured_block_ms) {
    if (s.phase != phase) continue;
    if (s.placement_id != pkey) continue;
    if (s.timing_boundary.empty()) continue;
    if (s.kernel.empty()) continue;
    if (s.covered_stages.size() < 2) continue;
    if (s.layer_index != layer) continue;
    if (!sample_matches_scope(s, chunk.ctx_lo, chunk.ctx_hi, chunk.rows)) continue;
    if (s.cpu_threads != cpu_threads) continue;
    if (!finite_positive(s.max_ms)) continue;
    std::vector<int> matched;
    if (sample_covers_layer_stages(s, stages, &matched)) {
      *matched_out = std::move(matched);
      return &s;
    }
  }
  return nullptr;
}

bool convex_block(const std::vector<int>& succ_offsets, const std::vector<int>& succ_edges,
                  const std::vector<int>& pred_offsets, const std::vector<int>& pred_edges,
                  const std::vector<int>& members) {
  const size_t n = succ_offsets.empty() ? 0 : succ_offsets.size() - 1;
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
    for (int k = succ_offsets[size_t(u)]; k < succ_offsets[size_t(u) + 1]; ++k) {
      const int v = succ_edges[size_t(k)];
      if (!from_s[size_t(v)]) {
        from_s[size_t(v)] = 1;
        stack.push_back(v);
      }
    }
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
    for (int k = pred_offsets[size_t(u)]; k < pred_offsets[size_t(u) + 1]; ++k) {
      const int v = pred_edges[size_t(k)];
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

bool finalize_csr_and_topo(ScheduleScratch& s, std::string* why);

// Builds the explicit cross-layer/cross-pass DAG into flat CSR arrays inside
// ScheduleScratch and runs O(N log N) deterministic Kahn's topological sort
// with zero heap allocations once `s` is pre-reserved.
bool build_graph(const std::vector<ChunkView>& chunks, bool vertical, std::string* why, ScheduleScratch& s) {
  s.items.clear();
  s.raw_edges.clear();
  s.topo.clear();
  int seq = 0;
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
      for (size_t si = 0; si < (*chunks.front().layers)[l].stages.size(); ++si) {
        const auto& st = (*chunks.front().layers)[l].stages[si];
        if (!is_upload_group_stage(st)) continue;
        s.items.push_back({int(l), -1, int(si), &st, 0, 0, 0, seq++});
      }
    }
    for (const auto& c : chunks) {
      for (size_t l = 0; l < c.layers->size(); ++l) {
        for (size_t si = 0; si < (*c.layers)[l].stages.size(); ++si) {
          const auto& st = (*c.layers)[l].stages[si];
          if (is_upload_group_stage(st)) continue;
          s.items.push_back({int(l), c.chunk, int(si), &st, c.ctx_lo, c.ctx_hi, c.rows, seq++});
        }
      }
    }
  } else {
    for (const auto& c : chunks) {
      for (size_t l = 0; l < c.layers->size(); ++l) {
        for (size_t si = 0; si < (*c.layers)[l].stages.size(); ++si) {
          const auto& st = (*c.layers)[l].stages[si];
          s.items.push_back({int(l), c.chunk, int(si), &st, c.ctx_lo, c.ctx_hi, c.rows, seq++});
        }
      }
    }
  }
  const size_t n_items = s.items.size();
  // O(1) lookup by (chunk_slot, layer): reuse prev_layer_gpu_offsets / kv_writeback_node
  // in ScheduleScratch so build_graph stays O(n_items * stages_per_layer) with 0 allocs.
  const size_t n_layers = chunks.front().layers->size();
  const size_t n_chunks = chunks.size();
  // Slots: 0..n_chunks-1 for chunks[0..n_chunks-1], slot n_chunks for vertical chunk == -1.
  const size_t n_slots = n_chunks + (vertical ? 1 : 0);
  const size_t grid_cells = n_slots * n_layers;
  s.prev_layer_gpu_offsets.assign(grid_cells + 1, -1);
  s.prev_layer_gpu_nodes.assign(grid_cells + 1, -1);
  s.kv_writeback_node.assign(grid_cells, -1);
  auto slot_of_chunk = [&](int chunk) -> int {
    if (vertical && chunk == -1) return int(n_chunks);
    if (chunk >= 0 && size_t(chunk) < n_chunks && chunks[size_t(chunk)].chunk == chunk) return chunk;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
      if (chunks[ci].chunk == chunk) return int(ci);
    }
    return -1;
  };
  for (size_t i = 0; i < n_items; ++i) {
    const Item& it = s.items[i];
    const int sl = slot_of_chunk(it.chunk);
    if (sl < 0 || it.layer < 0 || size_t(it.layer) >= n_layers) continue;
    const size_t cell = size_t(sl) * n_layers + size_t(it.layer);
    if (s.prev_layer_gpu_offsets[cell] < 0) s.prev_layer_gpu_offsets[cell] = int(i);
    s.prev_layer_gpu_nodes[cell] = int(i) + 1;
    if (it.stage->writes_kv_for_next_pass && s.kv_writeback_node[cell] < 0) {
      s.kv_writeback_node[cell] = int(i);
    }
  }
  auto find_node = [&](int layer, int chunk, int stage_idx) -> int {
    const int sl = slot_of_chunk(chunk);
    if (sl < 0 || layer < 0 || size_t(layer) >= n_layers) return -1;
    const size_t cell = size_t(sl) * n_layers + size_t(layer);
    const int lo = s.prev_layer_gpu_offsets[cell];
    const int hi = s.prev_layer_gpu_nodes[cell];
    if (lo < 0) return -1;
    for (int i = lo; i < hi; ++i) {
      if (s.items[size_t(i)].stage_idx == stage_idx) return i;
    }
    return -1;
  };
  auto kv_writeback_of = [&](int layer, int chunk) -> int {
    const int sl = slot_of_chunk(chunk);
    if (sl < 0 || layer < 0 || size_t(layer) >= n_layers) return -1;
    return s.kv_writeback_node[size_t(sl) * n_layers + size_t(layer)];
  };
  auto add_edge = [&](int from, int to) {
    if (from < 0 || to < 0 || from == to) return;
    s.raw_edges.emplace_back(from, to);
  };
  for (size_t i = 0; i < n_items; ++i) {
    const Item& it = s.items[i];
    const std::vector<interfaces::LayerWork>* stages = nullptr;
    if (vertical && it.chunk == -1) {
      stages = chunks.front().layers;
    } else {
      const int sl = slot_of_chunk(it.chunk);
      if (sl >= 0 && size_t(sl) < n_chunks) stages = chunks[size_t(sl)].layers;
    }
    if (!stages || size_t(it.layer) >= stages->size() ||
        size_t(it.stage_idx) >= (*stages)[size_t(it.layer)].stages.size()) {
      *why = "internal error: item resolves to no stage";
      return false;
    }
    for (int dep : it.stage->depends_on) {
      int target = -1;
      if (vertical && it.chunk >= 0 && find_upload_idx(size_t(it.layer), size_t(dep))) {
        target = find_node(it.layer, -1, dep);
      } else {
        target = find_node(it.layer, it.chunk, dep);
      }
      if (target < 0) {
        *why = "stage '" + it.stage->stage_id + "' depends on a stage quoted in no pass";
        return false;
      }
      add_edge(target, int(i));
    }
    if (it.chunk > 0 && is_kv_visible_attn(*it.stage)) {
      const int prev_sl = slot_of_chunk(it.chunk - 1);
      if (prev_sl >= 0 && it.layer >= 0 && size_t(it.layer) < n_layers) {
        const size_t prev_cell = size_t(prev_sl) * n_layers + size_t(it.layer);
        const int lo = s.prev_layer_gpu_offsets[prev_cell];
        const int hi = s.prev_layer_gpu_nodes[prev_cell];
        if (lo >= 0) {
          for (int j = lo; j < hi; ++j) {
            if (s.items[size_t(j)].stage->writes_kv_for_next_pass) {
              add_edge(j, int(i));
            }
          }
        }
      }
    }
    if (it.stage->waits_for_prev_layer_gpu && it.layer > 0) {
      const int sl = slot_of_chunk(it.chunk);
      if (sl >= 0) {
        const size_t prev_cell = size_t(sl) * n_layers + size_t(it.layer - 1);
        const int lo = s.prev_layer_gpu_offsets[prev_cell];
        const int hi = s.prev_layer_gpu_nodes[prev_cell];
        if (lo >= 0) {
          for (int j = lo; j < hi; ++j) {
            if (s.items[size_t(j)].stage->device == interfaces::WorkStage::Device::gpu) {
              add_edge(j, int(i));
            }
          }
        }
      }
    }
  }

  // Deduplicate edges and pack into flat CSR pred/succ arrays (zero inner allocations).
  return finalize_csr_and_topo(s, why);
}

bool finalize_csr_and_topo(ScheduleScratch& s, std::string* why) {
  const size_t n_items = s.items.size();
  std::sort(s.raw_edges.begin(), s.raw_edges.end());
  s.raw_edges.erase(std::unique(s.raw_edges.begin(), s.raw_edges.end()), s.raw_edges.end());

  s.pred_offsets.assign(n_items + 1, 0);
  s.succ_offsets.assign(n_items + 1, 0);
  for (const auto& [u, v] : s.raw_edges) {
    ++s.succ_offsets[size_t(u) + 1];
    ++s.pred_offsets[size_t(v) + 1];
  }
  for (size_t i = 0; i < n_items; ++i) {
    s.succ_offsets[i + 1] += s.succ_offsets[i];
    s.pred_offsets[i + 1] += s.pred_offsets[i];
  }
  s.succ_edges.resize(s.raw_edges.size());
  s.pred_edges.resize(s.raw_edges.size());
  // Reuse `indeg` temporarily as write cursors for succ and pred CSR packing.
  s.indeg.assign(s.succ_offsets.begin(), s.succ_offsets.begin() + ptrdiff_t(n_items));
  for (const auto& [u, v] : s.raw_edges) {
    s.succ_edges[size_t(s.indeg[size_t(u)]++)] = v;
  }
  s.indeg.assign(s.pred_offsets.begin(), s.pred_offsets.begin() + ptrdiff_t(n_items));
  for (const auto& [u, v] : s.raw_edges) {
    s.pred_edges[size_t(s.indeg[size_t(v)]++)] = u;
  }

  // Kahn's algorithm with min-heap by expansion order `seq` (O(N log N), zero allocs).
  s.indeg.resize(n_items);
  s.ready_heap.clear();
  auto cmp = [&](int a, int b) { return s.items[size_t(a)].seq > s.items[size_t(b)].seq; };
  for (size_t i = 0; i < n_items; ++i) {
    s.indeg[i] = s.pred_offsets[i + 1] - s.pred_offsets[i];
    if (s.indeg[i] == 0) {
      s.ready_heap.push_back(int(i));
      std::push_heap(s.ready_heap.begin(), s.ready_heap.end(), cmp);
    }
  }
  while (!s.ready_heap.empty()) {
    std::pop_heap(s.ready_heap.begin(), s.ready_heap.end(), cmp);
    const int pick = s.ready_heap.back();
    s.ready_heap.pop_back();
    s.topo.push_back(pick);
    for (int k = s.succ_offsets[size_t(pick)]; k < s.succ_offsets[size_t(pick) + 1]; ++k) {
      const int v = s.succ_edges[size_t(k)];
      if (--s.indeg[size_t(v)] == 0) {
        s.ready_heap.push_back(v);
        std::push_heap(s.ready_heap.begin(), s.ready_heap.end(), cmp);
      }
    }
  }
  if (s.topo.size() != n_items) {
    *why = "invalid stage graph: cycle detected";
    return false;
  }
  return true;
}

// Builds ONE streaming step's graph (either vertical chunk=-1 uploads only, or
// one pass's compute/transfer stages) while binding cross-pass KV finish times
// and vertical upload finish times into `s.item_min_start`.
bool build_streaming_step_graph(const ChunkView& chunk, bool vertical, bool uploads_only, bool is_first_chunk,
                                std::string* why, ScheduleScratch& s) {
  s.items.clear();
  s.raw_edges.clear();
  s.topo.clear();
  s.item_min_start.clear();
  int seq = 0;
  const size_t n_layers = chunk.layers ? chunk.layers->size() : 0;
  for (size_t l = 0; l < n_layers; ++l) {
    const auto& stages = (*chunk.layers)[l].stages;
    for (size_t si = 0; si < stages.size(); ++si) {
      const auto& st = stages[si];
      const bool is_up = is_upload_group_stage(st);
      if (uploads_only) {
        if (!is_up) continue;
        s.items.push_back({int(l), -1, int(si), &st, 0, 0, 0, seq++});
      } else {
        if (vertical && is_up) continue;
        s.items.push_back({int(l), chunk.chunk, int(si), &st, chunk.ctx_lo, chunk.ctx_hi, chunk.rows, seq++});
      }
    }
  }
  const size_t n_items = s.items.size();
  if (n_items == 0) return true;
  s.item_min_start.assign(n_items, 0.0);

  s.prev_layer_gpu_offsets.assign(n_layers + 1, -1);
  s.prev_layer_gpu_nodes.assign(n_layers + 1, -1);
  for (size_t i = 0; i < n_items; ++i) {
    const int l = s.items[i].layer;
    if (l < 0 || size_t(l) >= n_layers) continue;
    if (s.prev_layer_gpu_offsets[size_t(l)] < 0) s.prev_layer_gpu_offsets[size_t(l)] = int(i);
    s.prev_layer_gpu_nodes[size_t(l)] = int(i) + 1;
  }
  auto find_in_layer = [&](int layer, int stage_idx) -> int {
    if (layer < 0 || size_t(layer) >= n_layers) return -1;
    const int lo = s.prev_layer_gpu_offsets[size_t(layer)];
    const int hi = s.prev_layer_gpu_nodes[size_t(layer)];
    if (lo < 0) return -1;
    for (int i = lo; i < hi; ++i) {
      if (s.items[size_t(i)].stage_idx == stage_idx) return i;
    }
    return -1;
  };
  auto add_edge = [&](int from, int to) {
    if (from < 0 || to < 0 || from == to) return;
    s.raw_edges.emplace_back(from, to);
  };

  for (size_t i = 0; i < n_items; ++i) {
    const Item& it = s.items[i];
    for (int dep : it.stage->depends_on) {
      if (!uploads_only && vertical && dep >= 0 && size_t(dep) < s.upload_stage_stride) {
        const size_t slot = size_t(it.layer) * s.upload_stage_stride + size_t(dep);
        if (slot < s.upload_stage_end.size() && s.upload_stage_end[slot] >= 0.0) {
          s.item_min_start[i] = std::max(s.item_min_start[i], s.upload_stage_end[slot]);
          continue;
        }
      }
      const int target = find_in_layer(it.layer, dep);
      if (target < 0) {
        *why = "stage '" + it.stage->stage_id + "' depends on a stage quoted in no pass";
        return false;
      }
      add_edge(target, int(i));
    }
    if (!uploads_only && !is_first_chunk && is_kv_visible_attn(*it.stage)) {
      if (it.layer >= 0 && size_t(it.layer) < s.prev_pass_kv_end.size() &&
          s.prev_pass_kv_end[size_t(it.layer)] >= 0.0) {
        s.item_min_start[i] = std::max(s.item_min_start[i], s.prev_pass_kv_end[size_t(it.layer)]);
      }
    }
    if (!uploads_only && it.stage->waits_for_prev_layer_gpu && it.layer > 0) {
      const int lo = s.prev_layer_gpu_offsets[size_t(it.layer - 1)];
      const int hi = s.prev_layer_gpu_nodes[size_t(it.layer - 1)];
      if (lo >= 0) {
        for (int j = lo; j < hi; ++j) {
          if (s.items[size_t(j)].stage->device == interfaces::WorkStage::Device::gpu) {
            add_edge(j, int(i));
          }
        }
      }
    }
  }
  return finalize_csr_and_topo(s, why);
}

}  // namespace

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

PhasePrice price_chunks(const std::vector<ChunkView>& chunks, const OffloadPlan& placement,
                        const std::optional<int>& buffer_count, const SpeedTable& speed,
                        const std::vector<LogicalMeasurementSeries>& series_index, const DiagnosticPeakRates* peaks,
                        WorkPhase phase, const std::string& candidate_id, const std::string& scope, int cpu_threads,
                        std::vector<MeasuredTimeDiff>* measured_time_diffs, const TimeSource* time_source,
                        ScheduleScratch* scratch, bool collect_bounds, const std::string* precomputed_pkey) {
  PhasePrice out;
  if (chunks.empty()) {
    out.reason = "no layer work quoted for this phase";
    return out;
  }
  std::string local_pkey;
  const std::string* pkey_ptr = precomputed_pkey;
  if (!pkey_ptr) {
    local_pkey = make_placement_id(placement);
    pkey_ptr = &local_pkey;
  }
  const bool vertical = placement.order == interfaces::PrefillOrder::layer_by_layer;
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

  ScheduleScratch local_scratch;
  ScheduleScratch& sc = scratch ? *scratch : local_scratch;
  sc.ram_used.clear();
  sc.blocks.clear();
  sc.item_min_start.clear();

  Scheduler sch;
  sch.speed = &speed;
  sch.series_index = &series_index;
  sch.time_source = time_source;
  sch.peaks = peaks;
  sch.candidate_id = &candidate_id;
  sch.scope = &scope;
  sch.pkey = pkey_ptr;
  sch.phase = phase;
  sch.cpu_threads = cpu_threads;
  sch.collect_bounds = collect_bounds;
  sch.measured_time_diffs = measured_time_diffs;
  sch.vertical = vertical;
  sch.last_chunk = chunks.back().chunk;
  sch.s = &sc;
  const bool has_shared_ram = is_measured_transfer_rate(speed.shared_ram_bytes_per_ms);
  sch.ram_shared = !has_shared_ram;
  sch.ram_bandwidth = has_shared_ram ? speed.shared_ram_bytes_per_ms.value : 0.0;
  sch.total_rows = 0;
  for (const auto& c : chunks) sch.total_rows += c.rows;
  sch.phase_ctx = chunks.front().ctx_lo;
  sc.slot_free.assign(size_t(std::max(1, buffer_count.value_or(1))), 0.0);

  std::string why;
  if (!build_graph(chunks, vertical, &why, sc)) {
    out.reason = std::move(why);
    return out;
  }

  sc.node_block.assign(sc.items.size(), -1);
  if (!speed.measured_block_ms.empty()) {
    for (const auto& c : chunks) {
      for (size_t l = 0; l < c.layers->size(); ++l) {
        const auto& stages = (*c.layers)[l].stages;
        std::vector<int> covered_stages;
        const MeasuredStageSample* sample =
            match_whole_layer(speed, phase, *pkey_ptr, int(l), c, stages, &covered_stages, cpu_threads);
        if (!sample) continue;
        std::vector<int> nodes;
        for (int si : covered_stages) {
          for (size_t i = 0; i < sc.items.size(); ++i) {
            const Item& it = sc.items[i];
            if (it.layer == int(l) && it.chunk == c.chunk && it.stage_idx == si) {
              nodes.push_back(int(i));
              break;
            }
          }
        }
        if (nodes.size() != covered_stages.size()) continue;
        if (!convex_block(sc.succ_offsets, sc.succ_edges, sc.pred_offsets, sc.pred_edges, nodes)) continue;
        WholeMatch wm;
        wm.sample = sample;
        wm.nodes = std::move(nodes);
        const int b = int(sc.blocks.size());
        sc.blocks.push_back(std::move(wm));
        for (int n : sc.blocks.back().nodes) sc.node_block[size_t(n)] = b;
      }
    }
  }

  bool has_estimates = false;
  bool all_proven = true;
  ScheduleResult sched = sch.schedule(&has_estimates, &all_proven);
  if (!sched.ok) {
    out.reason = std::move(sched.fail);
    return out;
  }

  std::optional<double> wall_ms;
  double wall_noise_ms = 0.0;
  if (!speed.measured_block_ms.empty()) {
    auto pass_covers_all_items = [&](const MeasuredStageSample& s) {
      return whole_pass_sample_covers_items(s, [&](auto&& visit) {
        for (const auto& it : sc.items) {
          if (!visit(*it.stage)) break;
        }
      });
    };
    bool any_pass_work = false;
    double pass_ram_bytes = 0;
    double floor_h2d = 0, floor_d2h = 0, floor_disk = 0, floor_host = 0;
    for (const auto& it : sc.items) {
      if (it.stage->bytes > 0 || it.stage->flops > 0 || !it.stage->cpu_items.empty()) any_pass_work = true;
      if (stage_uses_ram(it.stage->device)) {
        if (!it.stage->cpu_items.empty()) {
          for (const auto& ci : it.stage->cpu_items) pass_ram_bytes += ci.bytes;
        } else {
          pass_ram_bytes += it.stage->bytes;
        }
      }
      using Device = interfaces::WorkStage::Device;
      const double st_floor = transfer_bus_floor_ms(*it.stage, speed, series_index, time_source);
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
    double pass_physical_floor = 0;
    if (peaks) {
      using PhysDevice = interfaces::WorkStage::Device;
      double phys_h2d = 0, phys_d2h = 0;
      for (const auto& it : sc.items) {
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
      d.measured_ms = s.max_ms;
      d.ratio = sched.ms > 0 ? s.max_ms / sched.ms : 0.0;
      d.spread_ms = s.max_ms >= s.min_ms ? s.max_ms - s.min_ms : 0.0;
      d.sample_count = s.sample_count;
      d.has_enough_samples = s.sample_count >= 2;
      measured_time_diffs->push_back(std::move(d));
    };
    for (const auto& s : speed.measured_block_ms) {
      if (s.placement_id != *pkey_ptr || !std::isfinite(s.max_ms) || s.max_ms < 0 ||
          !std::isfinite(s.min_ms) || s.min_ms < 0 || s.min_ms > s.max_ms + 1e-12) {
        continue;
      }
      if (s.phase != phase) continue;
      if ((s.timing_boundary.empty() && s.covered_stages.size() >= 2 && s.layer_index < 0) ||
          (s.timing_boundary == "pass" && s.layer_index < 0)) {
        bool used = false;
        for (const auto& b : sc.blocks) {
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
        if (any_pass_work && !(s.max_ms > 0)) {
          emit_pass_diff(s);
          out.reason = "physics contradiction: measured whole pass reports zero time for nonzero work";
          return out;
        }
        if (pass_transfer_floor > 0 && s.max_ms < pass_transfer_floor - 1e-9) {
          emit_pass_diff(s);
          out.reason = (floor_ram >= pass_transfer_floor - 1e-12 && floor_ram > 0 &&
                        std::max({floor_h2d, floor_d2h, floor_disk, floor_host}) < floor_ram - 1e-12)
                           ? "physics contradiction: measured whole pass faster than RAM bus floor"
                           : "physics contradiction: measured whole pass faster than transfer bus floor";
          return out;
        }
        if (pass_physical_floor > 0 && s.max_ms < pass_physical_floor - 1e-9) {
          emit_physical_min_diff(measured_time_diffs, scope, candidate_id, sch.phase_ctx, "pass",
                                 pass_physical_floor, s.max_ms, s.sample_count);
          emit_pass_diff(s);
          out.reason = "physics contradiction: measured whole pass faster than physical minimum";
          return out;
        }
        if (s.sample_count >= 2 &&
            (sched.ms < s.min_ms - 1e-12 || sched.ms > s.max_ms + 1e-12)) {
          emit_pass_diff(s);
        }
        if (s.sample_count < 2) has_estimates = true;
        if (!wall_ms || s.max_ms > *wall_ms) {
          wall_ms = s.max_ms;
          wall_noise_ms = std::max(0.0, s.max_ms - s.min_ms);
        }
      }
    }
  }
  out.ok = true;
  out.ms = wall_ms ? *wall_ms : sched.ms;
  out.noise_ms = wall_ms ? wall_noise_ms : sched.noise_ms;
  out.has_estimates = has_estimates;
  out.all_proven = all_proven;
  if (scratch != nullptr) {
    scratch->last_ram_shared = sch.ram_shared;
    scratch->last_watermark_breached = false;
    scratch->last_has_unpinned_ram_root = false;
    scratch->last_max_ram_intervals = std::max(sch.max_ram_intervals, scratch->ram_used.size());
    size_t one_time_upload_ram = 0;
    size_t max_ram_per_chunk = 0;
    const bool is_vertical = (placement.order == interfaces::PrefillOrder::layer_by_layer);
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
      size_t ram_in_chunk = 0;
      if (chunks[ci].layers) {
        for (const auto& lw : *chunks[ci].layers) {
          for (const auto& st : lw.stages) {
            if (!stage_uses_ram(st.device)) continue;
            if (is_vertical && is_upload_group_stage(st)) {
              if (ci == 0) ++one_time_upload_ram;
            } else {
              ++ram_in_chunk;
            }
          }
        }
      }
      max_ram_per_chunk = std::max(max_ram_per_chunk, ram_in_chunk);
    }
    scratch->last_max_ram_stages_per_pass = max_ram_per_chunk;
    scratch->last_one_time_upload_ram_stages = one_time_upload_ram;
  }
  if (collect_bounds) out.stage_time_bounds = std::move(sch.stage_time_bounds);
  return out;
}

void streaming_schedule_begin(StreamingSchedule& state, ScheduleScratch& scratch,
                              const OffloadPlan& placement, const std::optional<int>& buffer_count,
                              const SpeedTable& speed, int n_layers, int total_rows, int phase_ctx,
                              int cpu_threads, const bool* forced_keep_dev,
                              const double* forced_prefix_start,
                              const double* forced_prefix_need_bytes) {
  state = StreamingSchedule{};
  state.vertical = (placement.order == interfaces::PrefillOrder::layer_by_layer);
  const bool has_shared_ram = is_measured_transfer_rate(speed.shared_ram_bytes_per_ms);
  state.ram_shared = !has_shared_ram;
  state.ram_bandwidth = has_shared_ram ? speed.shared_ram_bytes_per_ms.value : 0.0;
  state.total_rows = total_rows;
  state.phase_ctx = phase_ctx;
  state.cpu_threads = cpu_threads;
  state.n_layers = std::max(0, n_layers);
  for (int d = 0; d < 6; ++d) {
    state.forced_keep_dev[d] = forced_keep_dev ? forced_keep_dev[d] : false;
    state.forced_prefix_start[d] = forced_prefix_start ? forced_prefix_start[d] : 0.0;
    state.forced_prefix_need_bytes[d] = forced_prefix_need_bytes ? forced_prefix_need_bytes[d] : 0.0;
    state.forced_prefix_end[d] = -1.0;
  }
  scratch.ram_used.clear();
  scratch.blocks.clear();
  scratch.held.clear();
  scratch.slot_free.assign(size_t(std::max(1, buffer_count.value_or(1))), 0.0);
  scratch.prev_pass_kv_end.assign(size_t(state.n_layers), -1.0);
  scratch.upload_stage_end.clear();
  scratch.upload_stage_stride = 0;
}

bool streaming_schedule_step(StreamingSchedule& state, ScheduleScratch& scratch,
                             const ChunkView& chunk, bool is_first_chunk, bool is_last_chunk,
                             const OffloadPlan& placement, const std::optional<int>& buffer_count,
                             const SpeedTable& speed,
                             const std::vector<LogicalMeasurementSeries>& series_index,
                             const DiagnosticPeakRates* peaks, WorkPhase phase,
                             const std::string& candidate_id, const std::string& scope,
                             std::vector<MeasuredTimeDiff>* measured_time_diffs,
                             const TimeSource* time_source, bool collect_bounds,
                             const std::string* precomputed_pkey) {
  if (state.failed) return false;
  if (!chunk.layers || int(chunk.layers->size()) != state.n_layers) {
    state.failed = true;
    state.fail_reason = "streaming schedule: pass layer count mismatch";
    return false;
  }
  bool needs_buffer = false;
  for (const auto& lw : *chunk.layers) {
    for (const auto& st : lw.stages) {
      if (st.waits_for_weight_buffer) needs_buffer = true;
    }
  }
  if (needs_buffer && (!buffer_count.has_value() || *buffer_count < 1)) {
    state.failed = true;
    state.fail_reason = "unknown or zero buffer_count: weight streaming requires L2-quoted buffer_count >= 1";
    return false;
  }

  std::string local_pkey;
  const std::string* pkey_ptr = precomputed_pkey;
  if (!pkey_ptr) {
    local_pkey = make_placement_id(placement);
    pkey_ptr = &local_pkey;
  }

  auto make_sched = [&]() {
    Scheduler sch;
    sch.speed = &speed;
    sch.series_index = &series_index;
    sch.time_source = time_source;
    sch.peaks = peaks;
    sch.candidate_id = &candidate_id;
    sch.scope = &scope;
    sch.pkey = pkey_ptr;
    sch.phase = phase;
    sch.cpu_threads = state.cpu_threads;
    sch.collect_bounds = collect_bounds;
    sch.measured_time_diffs = measured_time_diffs;
    sch.vertical = state.vertical;
    sch.last_chunk = is_last_chunk ? chunk.chunk : (chunk.chunk + 1);
    sch.ram_shared = state.ram_shared;
    sch.ram_bandwidth = state.ram_bandwidth;
    sch.has_pruned_gap = state.has_pruned_gap;
    sch.pruned_gap_lo = state.pruned_gap_lo;
    sch.pruned_gap_hi = state.pruned_gap_hi;
    sch.watermark_breached = &state.watermark_breached;
    sch.breached_dev = state.breached_dev;
    sch.breach_start = state.breach_start;
    sch.breach_bytes = state.breach_bytes;
    sch.total_rows = state.total_rows;
    sch.phase_ctx = state.phase_ctx;
    sch.t_gpu = state.t_gpu;
    sch.t_h2d = state.t_h2d;
    sch.t_d2h = state.t_d2h;
    sch.t_disk = state.t_disk;
    sch.t_host = state.t_host;
    sch.t_cpu = state.t_cpu;
    sch.t_ram = state.t_ram;
    sch.s = &scratch;
    return sch;
  };
  auto sync_back = [&](Scheduler& sch) {
    state.t_gpu = sch.t_gpu;
    state.t_h2d = sch.t_h2d;
    state.t_d2h = sch.t_d2h;
    state.t_disk = sch.t_disk;
    state.t_host = sch.t_host;
    state.t_cpu = sch.t_cpu;
    state.t_ram = sch.t_ram;
    state.max_ram_intervals = std::max(state.max_ram_intervals, sch.max_ram_intervals);
    scratch.last_max_ram_intervals = std::max(scratch.last_max_ram_intervals, state.max_ram_intervals);
    state.noise_ms += sch.total_noise_ms;
    if (collect_bounds) {
      for (auto& b : sch.stage_time_bounds) state.stage_time_bounds.push_back(std::move(b));
    }
  };

  // Phase 0 (vertical / layer_by_layer first pass): schedule all chunk == -1
  // weight-upload group stages first, recording per-(layer, stage) completion
  // times and held weight-buffer slots for all subsequent passes.
  if (state.vertical && is_first_chunk) {
    size_t max_s = 1;
    for (const auto& lw : *chunk.layers) max_s = std::max(max_s, lw.stages.size());
    scratch.upload_stage_stride = max_s;
    scratch.upload_stage_end.assign(size_t(state.n_layers) * max_s, -1.0);
    std::string why;
    if (!build_streaming_step_graph(chunk, /*vertical=*/true, /*uploads_only=*/true, /*is_first_chunk=*/true, &why,
                                    scratch)) {
      state.failed = true;
      state.fail_reason = std::move(why);
      return false;
    }
    if (!scratch.items.empty()) {
      size_t upload_ram_stages = 0;
      for (const auto& it : scratch.items) {
        if (stage_uses_ram(it.stage->device)) ++upload_ram_stages;
      }
      scratch.last_one_time_upload_ram_stages =
          std::max(scratch.last_one_time_upload_ram_stages, upload_ram_stages);
      scratch.node_block.assign(scratch.items.size(), -1);
      scratch.blocks.clear();
      Scheduler up_sch = make_sched();
      ScheduleResult up_res = up_sch.schedule(&state.has_estimates, &state.all_proven, /*clear_held=*/true);
      if (!up_res.ok) {
        state.failed = true;
        state.fail_reason = std::move(up_res.fail);
        return false;
      }
      sync_back(up_sch);
      state.makespan = std::max(state.makespan, up_res.ms);
      for (size_t i = 0; i < scratch.items.size(); ++i) {
        const Item& it = scratch.items[i];
        scratch.upload_stage_end[size_t(it.layer) * max_s + size_t(it.stage_idx)] = scratch.ends[i];
      }
    }
  }

  // Main pass stages (all stages for pass_by_pass; non-upload stages for layer_by_layer).
  std::string why;
  if (!build_streaming_step_graph(chunk, state.vertical, /*uploads_only=*/false, is_first_chunk, &why, scratch)) {
    state.failed = true;
    state.fail_reason = std::move(why);
    return false;
  }
  if (!scratch.items.empty()) {
    scratch.node_block.assign(scratch.items.size(), -1);
    scratch.blocks.clear();
    Scheduler sch = make_sched();
    ScheduleResult res = sch.schedule(&state.has_estimates, &state.all_proven, /*clear_held=*/!state.vertical);
    if (!res.ok) {
      state.failed = true;
      state.fail_reason = std::move(res.fail);
      return false;
    }
    sync_back(sch);
    state.makespan = std::max(state.makespan, res.ms);

    // Record per-layer KV writeback completion time across ALL
    // writes_kv_for_next_pass producers (e.g., both GPU kv_writeback and PCIe
    // D2H kv_writeback_host) so the next pass's reads_prior_pass_kv waits on
    // every producer, matching build_graph.
    scratch.prev_pass_kv_end.assign(size_t(state.n_layers), -1.0);
    for (size_t i = 0; i < scratch.items.size(); ++i) {
      const Item& it = scratch.items[i];
      if (it.stage->writes_kv_for_next_pass && it.layer >= 0 && size_t(it.layer) < scratch.prev_pass_kv_end.size()) {
        scratch.prev_pass_kv_end[size_t(it.layer)] =
            std::max(scratch.prev_pass_kv_end[size_t(it.layer)], scratch.ends[i]);
      }
    }
  }

  // Prune completed shared-RAM intervals after EVERY pass using canonical
  // coalesced intervals + bounded prefix-demand retention for any late-debuting
  // retry channel:
  // - Contiguous equal-rate passes collapse to 1 interval automatically in ram_commit.
  // - Disjoint gapped retries retain ONLY the exact prefix [prefix_start, T_prefix]
  //   accumulating `forced_prefix_need_bytes` free RAM capacity, and prune the dead
  //   middle (T_prefix, active_prune_before) while tracking [pruned_gap_lo, pruned_gap_hi]
  //   so any overlap is detected with 100% mathematical soundness.
  if (!state.ram_shared) {
    bool pass_used_dev[6] = {false, false, false, false, false, false};
    size_t pass_ram_stages = 0;
    uint8_t pass_ram_dev_mask = 0;
    bool pass_has_ram_root = false;
    for (size_t i = 0; i < scratch.items.size(); ++i) {
      const Item& it = scratch.items[i];
      const int d = static_cast<int>(it.stage->device);
      if (d >= 0 && d < 6) {
        pass_used_dev[d] = true;
        const bool is_root =
            (scratch.pred_offsets[i] == scratch.pred_offsets[i + 1]) &&
            !it.stage->waits_for_prev_layer_gpu &&
            !it.stage->reads_prior_pass_kv &&
            !it.stage->waits_for_weight_buffer;
        if (is_root) state.main_root_used_dev[d] = true;
        if (stage_uses_ram(it.stage->device)) {
          ++pass_ram_stages;
          pass_ram_dev_mask = static_cast<uint8_t>(pass_ram_dev_mask | (1u << d));
          if (is_root) pass_has_ram_root = true;
        }
      }
    }
    scratch.last_ram_shared = false;
    scratch.last_max_ram_stages_per_pass = std::max(scratch.last_max_ram_stages_per_pass, pass_ram_stages);
    if (state.watermark_breached) scratch.last_watermark_breached = true;
    if (is_first_chunk) {
      state.pass0_ram_dev_mask = pass_ram_dev_mask;
    } else {
      int ram_dev_cnt = 0;
      for (int d = 0; d < 6; ++d) {
        if ((pass_ram_dev_mask & (1u << d)) != 0) ++ram_dev_cnt;
      }
      if (pass_ram_dev_mask != state.pass0_ram_dev_mask || (ram_dev_cnt >= 2 && pass_has_ram_root)) {
        scratch.last_has_unpinned_ram_root = true;
      }
    }
    if (!scratch.ram_used.empty()) {
    const double dev_clocks[6] = {state.t_gpu, state.t_cpu, state.t_h2d,
                                  state.t_d2h, state.t_disk, state.t_host};
    double active_prune_before = std::numeric_limits<double>::infinity();
    bool any_waiting_prefix = false;
    bool prefix_still_unfilled = false;
    double keep_prefix_until = 0.0;
    for (int d = 0; d < 6; ++d) {
      const bool active = pass_used_dev[d] || state.main_root_used_dev[d];
      if (active) {
        active_prune_before = std::min(active_prune_before, dev_clocks[d]);
      }
      if (state.forced_keep_dev[d]) {
        if (dev_clocks[d] > state.forced_prefix_start[d] + 1e-9) {
          // Channel `d` has debuted and advanced; its live clock bounds future work.
          active_prune_before = std::min(active_prune_before, dev_clocks[d]);
        } else {
          any_waiting_prefix = true;
          if (state.forced_prefix_end[d] < 0.0 && state.forced_prefix_need_bytes[d] > 0.0 &&
              state.ram_bandwidth > 0.0) {
            // Integrate cumulative free RAM capacity over canonical sorted ram_used
            // from forced_prefix_start[d] up to the last interval's end (or active clock).
            double t_cur = state.forced_prefix_start[d];
            double free_acc = 0.0;
            const double need_b = state.forced_prefix_need_bytes[d];
            double t_found = -1.0;
            for (const auto& iv : scratch.ram_used) {
              if (iv.end <= t_cur + 1e-12) continue;
              if (iv.start > t_cur + 1e-12) {
                const double gap_cap = state.ram_bandwidth * (iv.start - t_cur);
                if (free_acc + gap_cap >= need_b - 1e-9) {
                  t_found = t_cur + std::max(0.0, need_b - free_acc) / state.ram_bandwidth;
                  break;
                }
                free_acc += gap_cap;
                t_cur = iv.start;
              }
              const double free_rate = std::max(0.0, state.ram_bandwidth - iv.rate);
              if (free_rate > 1e-12) {
                const double seg_cap = free_rate * (iv.end - t_cur);
                if (free_acc + seg_cap >= need_b - 1e-9) {
                  t_found = t_cur + std::max(0.0, need_b - free_acc) / free_rate;
                  break;
                }
                free_acc += seg_cap;
              }
              t_cur = std::max(t_cur, iv.end);
            }
            if (t_found < 0.0 && std::isfinite(active_prune_before) && active_prune_before > t_cur + 1e-12) {
              const double tail_cap = state.ram_bandwidth * (active_prune_before - t_cur);
              if (free_acc + tail_cap >= need_b - 1e-9) {
                t_found = t_cur + std::max(0.0, need_b - free_acc) / state.ram_bandwidth;
              }
            }
            if (t_found >= 0.0) state.forced_prefix_end[d] = t_found;
          }
          if (state.forced_prefix_end[d] >= 0.0) {
            keep_prefix_until = std::max(keep_prefix_until, state.forced_prefix_end[d]);
          } else {
            prefix_still_unfilled = true;
          }
        }
      }
    }
    for (double kv_end : scratch.prev_pass_kv_end) {
      if (kv_end >= 0.0) active_prune_before = std::min(active_prune_before, kv_end);
    }
    if (!prefix_still_unfilled && std::isfinite(active_prune_before) && active_prune_before > 0.0) {
      const double cut_hi = active_prune_before - 1e-9;
      const double cut_lo = any_waiting_prefix ? (keep_prefix_until - 1e-9) : -1.0;
      if (cut_hi > cut_lo + 1e-9) {
        size_t keep = 0;
        double dropped_lo = std::numeric_limits<double>::infinity();
        double dropped_hi = 0.0;
        for (size_t i = 0; i < scratch.ram_used.size(); ++i) {
          const auto& iv = scratch.ram_used[i];
          const bool in_prefix = any_waiting_prefix && (iv.start < keep_prefix_until - 1e-9);
          const bool in_tail = (iv.end > cut_hi);
          if (in_prefix || in_tail) {
            scratch.ram_used[keep++] = iv;
          } else {
            dropped_lo = std::min(dropped_lo, iv.start);
            dropped_hi = std::max(dropped_hi, iv.end);
          }
        }
        if (keep < scratch.ram_used.size()) {
          if (!state.has_pruned_gap) {
            state.has_pruned_gap = true;
            state.pruned_gap_lo = dropped_lo;
            state.pruned_gap_hi = dropped_hi;
          } else {
            state.pruned_gap_lo = std::min(state.pruned_gap_lo, dropped_lo);
            state.pruned_gap_hi = std::max(state.pruned_gap_hi, dropped_hi);
          }
          scratch.ram_used.resize(keep);
        }
      }
    }
    state.max_ram_intervals = std::max(state.max_ram_intervals, scratch.ram_used.size());
    scratch.last_max_ram_intervals = std::max(scratch.last_max_ram_intervals, state.max_ram_intervals);
    }
  }
  return true;
}

bool has_matching_measured_block(const SpeedTable& speed, const OffloadPlan& placement,
                                 const std::string* precomputed_pkey, int n_layers, int cpu_threads,
                                 std::span<const PassShape> passes,
                                 PassLayersLoader pass_loader, void* loader_ctx,
                                 MeasuredBlockMatch* match_out) {
  if (match_out) *match_out = {};
  if (speed.measured_block_ms.empty() || passes.empty()) return false;
  std::string local_pkey;
  const std::string& pkey = precomputed_pkey ? *precomputed_pkey : (local_pkey = make_placement_id(placement));
  int total_rows = 0;
  for (const auto& ps : passes) total_rows += ps.rows;
  const int span_ctx_lo = passes.front().context_pos;
  const int span_ctx_hi = passes.back().context_pos + passes.back().rows;
  const WorkPhase span_phase = passes.front().phase;
  const bool vertical = (placement.order == interfaces::PrefillOrder::layer_by_layer);

  for (const auto& s : speed.measured_block_ms) {
    if (s.placement_id != pkey) continue;
    if (s.cpu_threads != cpu_threads) continue;
    if (s.kernel.empty()) continue;
    if (!std::isfinite(s.max_ms) || s.max_ms < 0 || !std::isfinite(s.min_ms) || s.min_ms < 0 ||
        s.min_ms > s.max_ms + 1e-12) {
      continue;
    }
    // Whole-layer block override: check EVERY actual matching pass via shared
    // sample_covers_layer_stages (zero allocs).
    if (s.layer_index >= 0 && s.layer_index < n_layers && !s.timing_boundary.empty() &&
        s.covered_stages.size() >= 2 && finite_positive(s.max_ms)) {
      for (size_t pi = 0; pi < passes.size(); ++pi) {
        const auto& ps = passes[pi];
        if (s.phase != ps.phase || !sample_matches_scope(s, ps.context_pos, ps.context_pos + ps.rows, ps.rows)) {
          continue;
        }
        if (pass_loader != nullptr) {
          const auto* layers = pass_loader(loader_ctx, pi);
          if (!layers || size_t(s.layer_index) >= layers->size()) continue;
          if (!sample_covers_layer_stages(s, (*layers)[size_t(s.layer_index)].stages, nullptr)) continue;
        }
        if (match_out) {
          match_out->sample = &s;
          match_out->layer_index = s.layer_index;
        }
        return true;
      }
      continue;
    }
    // Whole-pass wall override: reuse the EXACT SAME whole_pass_sample_covers_items
    // 1-to-1 stage-signature + multiplicity matcher across EVERY actual pass!
    if (s.layer_index < 0 &&
        ((s.timing_boundary.empty() && s.covered_stages.size() >= 2) || s.timing_boundary == "pass")) {
      if (s.phase != span_phase) continue;
      const int match_rows = (passes.size() == 1) ? passes.front().rows : total_rows;
      if (!sample_matches_scope(s, span_ctx_lo, span_ctx_hi, match_rows)) continue;
      if (s.covered_stages.empty() || s.covered_devices.size() != s.covered_stages.size() ||
          s.covered_kernels.size() != s.covered_stages.size()) {
        continue;
      }
      if (pass_loader != nullptr) {
        const bool ok = whole_pass_sample_covers_items(s, [&](auto&& visit) {
          for (size_t pi = 0; pi < passes.size(); ++pi) {
            const auto* layers = pass_loader(loader_ctx, pi);
            if (!layers) return;
            for (const auto& lw : *layers) {
              for (const auto& st : lw.stages) {
                if (vertical && pi > 0 && is_upload_group_stage(st)) continue;
                if (!visit(st)) return;
              }
            }
          }
        });
        if (!ok) continue;
      }
      if (match_out) {
        match_out->sample = &s;
        match_out->layer_index = -1;
      }
      return true;
    }
  }
  return false;
}

IsolatedPassProbe streaming_schedule_probe_isolated_pass(
    const StreamingSchedule& state, ScheduleScratch& scratch, const ChunkView& chunk, bool is_first_chunk,
    bool is_last_chunk, const OffloadPlan& placement, const std::optional<int>& buffer_count,
    const SpeedTable& speed, const std::vector<LogicalMeasurementSeries>& series_index, WorkPhase phase,
    const std::string& candidate_id, const std::string& scope, const TimeSource* time_source,
    const std::string* precomputed_pkey, std::vector<ScheduleScratch::StageSeg>* affine_out,
    bool append_affine) {
  IsolatedPassProbe out;
  if (!chunk.layers || int(chunk.layers->size()) != state.n_layers) {
    out.fail_reason = "streaming schedule: pass layer count mismatch";
    return out;
  }
  if (state.vertical && (is_first_chunk || is_last_chunk)) {
    out.ok = true;
    out.self_contained = false;
    return out;
  }

  std::string local_pkey;
  const std::string* pkey_ptr = precomputed_pkey;
  if (!pkey_ptr) {
    local_pkey = make_placement_id(placement);
    pkey_ptr = &local_pkey;
  }

  // Save prev_pass_kv_end by temporarily swapping with probe_kv_end filled with -1e9.
  scratch.probe_kv_end.assign(size_t(state.n_layers), -1e9);
  scratch.prev_pass_kv_end.swap(scratch.probe_kv_end);

  std::string why;
  if (!build_streaming_step_graph(chunk, state.vertical, /*uploads_only=*/false, is_first_chunk, &why, scratch)) {
    scratch.prev_pass_kv_end.swap(scratch.probe_kv_end);
    out.fail_reason = std::move(why);
    return out;
  }
  // Check whether any active stage in THIS pass actually touches the weight-buffer pool
  // with nonzero bytes/transfers (0-byte weight_upload with no copy_start has dur=0 and
  // is completely time-translation invariant once max(slot_free) <= state.t_gpu).
  for (const auto& it : scratch.items) {
    const bool real_buf_wait =
        it.stage->waits_for_weight_buffer &&
        (it.stage->bytes > 0.0 || it.stage->needs_copy_start || !it.stage->depends_on.empty());
    if (real_buf_wait) {
      scratch.prev_pass_kv_end.swap(scratch.probe_kv_end);
      out.ok = true;
      out.self_contained = false;
      return out;
    }
  }
  // If any stage is still blocked by an unfinished vertical upload_stage_end (> state.t_gpu),
  // this pass is not yet time-translation invariant. Otherwise clear item_min_start to -1e9
  // so any unblocked non-GPU root stage genuinely sees resource_now(dev) = -1e9 and fails
  // all_started_ge_0 cleanly.
  for (double& ms : scratch.item_min_start) {
    if (ms > state.t_gpu + 1e-12) {
      scratch.prev_pass_kv_end.swap(scratch.probe_kv_end);
      out.ok = true;
      out.self_contained = false;
      return out;
    }
    ms = -1e9;
  }

  // Save slot_free and ram_used; run isolated probe with slot_free = {0.0, ...}
  // and empty ram_used so isolated pass timing is completely decoupled from
  // live streaming state.
  scratch.saved_slot_free.assign(scratch.slot_free.begin(), scratch.slot_free.end());
  scratch.slot_free.assign(scratch.saved_slot_free.size(), 0.0);
  scratch.probe_ram_used.clear();
  scratch.ram_used.swap(scratch.probe_ram_used);

  scratch.node_block.assign(scratch.items.size(), -1);
  scratch.blocks.clear();
  if (affine_out && !append_affine) affine_out->clear();

  Scheduler sch;
  sch.speed = &speed;
  sch.series_index = &series_index;
  sch.time_source = time_source;
  sch.candidate_id = &candidate_id;
  sch.scope = &scope;
  sch.pkey = pkey_ptr;
  sch.phase = phase;
  sch.cpu_threads = state.cpu_threads;
  sch.collect_bounds = false;
  sch.vertical = state.vertical;
  sch.last_chunk = is_last_chunk ? chunk.chunk : (chunk.chunk + 1);
  sch.ram_shared = state.ram_shared;
  sch.ram_bandwidth = state.ram_bandwidth;
  sch.total_rows = state.total_rows;
  sch.phase_ctx = state.phase_ctx;
  // Isolate from all non-GPU prior clocks: t_gpu = 0, everything else = -1e9.
  sch.t_gpu = 0.0;
  sch.t_cpu = -1e9;
  sch.t_h2d = -1e9;
  sch.t_d2h = -1e9;
  sch.t_disk = -1e9;
  sch.t_host = -1e9;
  sch.t_ram = -1e9;
  sch.s = &scratch;
  sch.record_affine = affine_out;

  bool has_est = false;
  bool all_prov = true;
  ScheduleResult res = sch.schedule(&has_est, &all_prov, /*clear_held=*/!state.vertical);

  // Restore real prev_pass_kv_end, slot_free, and ram_used; keep isolated probe results.
  if (!state.vertical) scratch.held.clear();
  scratch.ram_used.swap(scratch.probe_ram_used);
  scratch.probe_slot_free.assign(scratch.slot_free.begin(), scratch.slot_free.end());
  scratch.slot_free.assign(scratch.saved_slot_free.begin(), scratch.saved_slot_free.end());
  scratch.prev_pass_kv_end.swap(scratch.probe_kv_end);
  if (!res.ok) {
    out.fail_reason = std::move(res.fail);
    return out;
  }

  scratch.probe_kv_end.assign(size_t(state.n_layers), -1.0);
  double max_kv_end = -1e9;
  for (size_t i = 0; i < scratch.items.size(); ++i) {
    const Item& it = scratch.items[i];
    if (it.stage->writes_kv_for_next_pass && it.layer >= 0 && size_t(it.layer) < scratch.probe_kv_end.size()) {
      scratch.probe_kv_end[size_t(it.layer)] = std::max(scratch.probe_kv_end[size_t(it.layer)], scratch.ends[i]);
      max_kv_end = std::max(max_kv_end, scratch.ends[i]);
    }
  }
  double max_slot_end = -1e9;
  for (double sf : scratch.probe_slot_free) max_slot_end = std::max(max_slot_end, sf);
  double max_ram_used_end = -1e9;
  for (const auto& iv : scratch.probe_ram_used) max_ram_used_end = std::max(max_ram_used_end, iv.end);
  const double max_other = std::max(
      {sch.t_cpu, sch.t_h2d, sch.t_d2h, sch.t_disk, sch.t_host, sch.t_ram, max_kv_end, max_slot_end, max_ram_used_end});
  const bool self_ok = sch.all_started_ge_0 && !sch.any_waited_buf && !sch.any_ram_contention &&
                       std::fabs(res.ms - sch.t_gpu) <= 1e-12 * std::max(1.0, res.ms) &&
                       max_other <= sch.t_gpu + 1e-12 * std::max(1.0, sch.t_gpu);
  out.ok = true;
  out.self_contained = self_ok;
  out.has_estimates = has_est;
  out.all_proven = all_prov;
  out.ms = res.ms;
  out.noise_ms = res.noise_ms;
  out.argmax_hash = sch.argmax_hash;
  out.end_cpu = sch.t_cpu;
  out.end_h2d = sch.t_h2d;
  out.end_d2h = sch.t_d2h;
  out.end_disk = sch.t_disk;
  out.end_host = sch.t_host;
  out.end_ram = sch.t_ram;
  (void)buffer_count;
  return out;
}

void streaming_schedule_advance_affine_run(StreamingSchedule& state, ScheduleScratch& scratch, double delta_ms,
                                           double delta_noise_ms, const IsolatedPassProbe& last_probe) {
  const double t_end = state.t_gpu + delta_ms;
  const double last_base = t_end - last_probe.ms;
  state.t_gpu = t_end;
  if (last_probe.end_cpu > -1e8) state.t_cpu = std::max(state.t_cpu, last_base + last_probe.end_cpu);
  if (last_probe.end_h2d > -1e8) state.t_h2d = std::max(state.t_h2d, last_base + last_probe.end_h2d);
  if (last_probe.end_d2h > -1e8) state.t_d2h = std::max(state.t_d2h, last_base + last_probe.end_d2h);
  if (last_probe.end_disk > -1e8) state.t_disk = std::max(state.t_disk, last_base + last_probe.end_disk);
  if (last_probe.end_host > -1e8) state.t_host = std::max(state.t_host, last_base + last_probe.end_host);
  if (last_probe.end_ram > -1e8) state.t_ram = std::max(state.t_ram, last_base + last_probe.end_ram);
  state.makespan = std::max(state.makespan, t_end);
  state.noise_ms += delta_noise_ms;
  if (last_probe.has_estimates) state.has_estimates = true;
  if (!last_probe.all_proven) state.all_proven = false;
  if (scratch.prev_pass_kv_end.size() < size_t(state.n_layers)) {
    scratch.prev_pass_kv_end.assign(size_t(state.n_layers), -1.0);
  }
  for (size_t l = 0; l < size_t(state.n_layers) && l < scratch.probe_kv_end.size(); ++l) {
    if (scratch.probe_kv_end[l] >= 0.0) {
      scratch.prev_pass_kv_end[l] = last_base + scratch.probe_kv_end[l];
    } else {
      scratch.prev_pass_kv_end[l] = -1.0;
    }
  }
  for (size_t si = 0; si < scratch.slot_free.size() && si < scratch.probe_slot_free.size(); ++si) {
    if (scratch.probe_slot_free[si] > 0.0) {
      scratch.slot_free[si] = std::max(scratch.slot_free[si], last_base + scratch.probe_slot_free[si]);
    }
  }
  if (!state.ram_shared && !scratch.probe_ram_used.empty()) {
    // Prune older ram_used intervals (all <= old_t_gpu <= last_base) into the
    // watermark-guarded pruned gap if needed so ram_used stays strictly within
    // its pre-reserved capacity (zero heap allocations during lookups).
    if (scratch.ram_used.size() + scratch.probe_ram_used.size() > scratch.ram_used.capacity()) {
      double dropped_lo = std::numeric_limits<double>::infinity();
      double dropped_hi = 0.0;
      for (const auto& iv : scratch.ram_used) {
        dropped_lo = std::min(dropped_lo, iv.start);
        dropped_hi = std::max(dropped_hi, iv.end);
      }
      if (dropped_hi > dropped_lo) {
        if (!state.has_pruned_gap) {
          state.has_pruned_gap = true;
          state.pruned_gap_lo = dropped_lo;
          state.pruned_gap_hi = dropped_hi;
        } else {
          state.pruned_gap_lo = std::min(state.pruned_gap_lo, dropped_lo);
          state.pruned_gap_hi = std::max(state.pruned_gap_hi, dropped_hi);
        }
      }
      scratch.ram_used.clear();
    }
    for (const auto& iv : scratch.probe_ram_used) {
      const double s0 = last_base + iv.start;
      const double s1 = last_base + iv.end;
      if (!scratch.ram_used.empty() &&
          std::fabs(scratch.ram_used.back().end - s0) <= 1e-9 &&
          std::fabs(scratch.ram_used.back().rate - iv.rate) <= 1e-9 * std::max(1.0, iv.rate)) {
        scratch.ram_used.back().end = s1;
      } else {
        scratch.ram_used.push_back({s0, s1, iv.rate});
      }
    }
    scratch.last_max_ram_intervals = std::max(scratch.last_max_ram_intervals, scratch.ram_used.size());
  }
}

PhasePrice streaming_schedule_finish(StreamingSchedule& state) {
  PhasePrice out;
  if (state.failed) {
    out.reason = state.fail_reason.empty() ? "streaming schedule failed" : state.fail_reason;
    return out;
  }
  out.ok = true;
  out.ms = state.makespan;
  out.noise_ms = state.noise_ms;
  out.has_estimates = state.has_estimates;
  out.all_proven = state.all_proven;
  out.stage_time_bounds = std::move(state.stage_time_bounds);
  return out;
}

}  // namespace flyx::plan
