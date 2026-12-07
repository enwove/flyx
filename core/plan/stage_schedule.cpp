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
const char* ram_contention_mode_name(RamContentionMode mode) noexcept {
  switch (mode) {
    case RamContentionMode::joint_measured_rates: return "joint_measured_rates";
    case RamContentionMode::aggregate_bandwidth_cap: return "aggregate_bandwidth_cap";
    case RamContentionMode::conservative_serialized: return "conservative_serialized_score";
  }
  return "conservative_serialized_score";
}

const ConcurrentRamProfile* find_joint_ram_profile(const SpeedTable& speed, int cpu_threads,
                                                   HostMemoryClass mem_class) {
  const ConcurrentRamProfile* fallback = nullptr;
  for (const auto& p : speed.concurrent_ram_profiles) {
    if (p.sample_count < 2) continue;
    const bool has_any_rate = (p.concurrent_cpu_bytes_per_ms > 0 &&
                               (p.concurrent_dma_h2d_bytes_per_ms > 0 || p.concurrent_dma_d2h_bytes_per_ms > 0)) ||
                              (p.concurrent_h2d_with_d2h_bytes_per_ms > 0 && p.concurrent_d2h_with_h2d_bytes_per_ms > 0);
    if (!has_any_rate) continue;
    if (p.cpu_threads == cpu_threads && p.memory_class == mem_class) return &p;
    if (!fallback && p.memory_class == mem_class) fallback = &p;
  }
  return fallback;
}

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
      r.contradicted = b.contradicted;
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
                    ", phase=" + phase_name(phase) +
                    (tb.contradicted ? " (speed series contradiction)" : "");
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
  double copy_slot_wait_ms = 0.0;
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
  bool collect_trace = false;
  int group_id = 0;
  std::vector<MeasuredTimeDiff>* measured_time_diffs = nullptr;
  bool ram_shared = true;
  RamContentionMode ram_mode = RamContentionMode::conservative_serialized;
  const ConcurrentRamProfile* ram_profile = nullptr;
  double ram_bandwidth = 0;
  int archived_slot_cursor = 0;
  bool has_pruned_gap = false;
  double pruned_gap_lo = 0.0;
  double pruned_gap_hi = 0.0;
  bool* watermark_breached = nullptr;
  bool* breached_dev = nullptr;
  double* breach_start = nullptr;
  double* breach_bytes = nullptr;

  double t_gpu = 0, t_h2d = 0, t_d2h = 0, t_disk = 0, t_host = 0, t_cpu = 0, t_ram = 0;
  double total_noise_ms = 0;
  double copy_slot_wait_ms = 0.0;  // Section 3: chunk uploads stalled on copy-ring slots
  size_t max_ram_intervals = 0;
  ScheduleScratch* s = nullptr;
  std::vector<StageTimeBound> stage_time_bounds;
  std::vector<ScheduledEventTrace> event_trace;
  std::vector<RamOverlapInterval> ram_overlaps;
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
    auto& slot_uploaded = s->slot_uploaded;
    if (slot_uploaded.size() < slot_free.size()) slot_uploaded.assign(slot_free.size(), 0.0);
    auto& starts = s->starts;
    auto& ends = s->ends;
    auto& crit_pred = s->crit_pred;
    auto& done = s->done;
    auto& layer_chunk_gpu = s->layer_chunk_gpu;
    auto& held = s->held;
    auto& blocks = s->blocks;
    const auto& node_block = s->node_block;

    starts.assign(items.size(), 0.0);
    ends.assign(items.size(), 0.0);
    crit_pred.assign(items.size(), -1);
    done.assign(items.size(), 0);
    layer_chunk_gpu.clear();
    if (clear_held) held.clear();
    if (collect_trace) {
      event_trace.clear();
      ram_overlaps.clear();
    }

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
        if (rep.assigned_slot >= 0) {
          slot = size_t(rep.assigned_slot) % slot_free.size();
        } else if (rep.stage->weight_buffer_slot >= 0) {
          slot = size_t(rep.stage->weight_buffer_slot) % slot_free.size();
        } else {
          slot = size_t(archived_slot_cursor++) % slot_free.size();
        }
        start = std::max(start, slot_free[slot]);
        held_set(rep.layer, bkey, int(slot));
        slot_uploaded[slot] = std::max(slot_uploaded[slot], start + sample->max_ms);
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
      const int match_rows = st.measurement_rows > 0 ? st.measurement_rows :
          (it.chunk_rows > 0 ? it.chunk_rows : (it.chunk == -1 ? std::max(1, total_rows) : 1));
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
      int best_pred_node = -1;
      uint64_t win_src = 1u + uint64_t(static_cast<int>(st.device));
      if (size_t(n) < s->item_min_start.size() && s->item_min_start[size_t(n)] > start) {
        start = s->item_min_start[size_t(n)];
        best_pred_node = -1;
        win_src = 100u;
      }
      const int pb = pred_offsets[size_t(n)];
      const int pe = pred_offsets[size_t(n) + 1];
      for (int k = pb; k < pe; ++k) {
        const int pred_idx = pred_edges[size_t(k)];
        if (ends[size_t(pred_idx)] > start) {
          start = ends[size_t(pred_idx)];
          best_pred_node = pred_idx;
          win_src = 1000u + uint64_t(pred_idx);
        }
      }
      if (st.waits_for_prev_layer_gpu && it.layer > 0) {
        const double pl_end = layer_chunk_end(it.layer - 1, it.chunk);
        if (pl_end > start) {
          start = pl_end;
          best_pred_node = -1;
          win_src = 2000000u + uint64_t(it.layer);
        }
      }
      int held_slot = -1;
      if (st.needs_host_bounce && st.device == Device::host_ram_stage && !slot_uploaded.empty()) {
        const size_t bslot = (it.assigned_slot >= 0)
                                 ? (size_t(it.assigned_slot) % slot_uploaded.size())
                                 : (st.weight_buffer_slot >= 0 ? (size_t(st.weight_buffer_slot) % slot_uploaded.size())
                                                               : 0u);
        if (slot_uploaded[bslot] > start) {
          start = slot_uploaded[bslot];
          best_pred_node = -1;
          win_src = 2500000u + uint64_t(bslot);
        }
      }
      if (st.waits_for_weight_buffer) {
        if (st.bytes > 0.0 || st.needs_copy_start || !st.depends_on.empty()) any_waited_buf = true;
        const int bkey = buffer_key(it.chunk);
        size_t slot = 0;
        if (it.assigned_slot >= 0) {
          slot = size_t(it.assigned_slot) % slot_free.size();
        } else if (st.weight_buffer_slot >= 0) {
          slot = size_t(st.weight_buffer_slot) % slot_free.size();
        } else {
          slot = size_t(archived_slot_cursor++) % slot_free.size();
        }
        if (slot_free[slot] > start) {
          start = slot_free[slot];
          best_pred_node = -1;
          win_src = 3000000u + uint64_t(slot);
        }
        if (st.needs_host_bounce && slot < slot_uploaded.size() && slot_uploaded[slot] > start) {
          start = slot_uploaded[slot];
          best_pred_node = -1;
          win_src = 3500000u + uint64_t(slot);
        }
        held_set(it.layer, bkey, int(slot));
        held_slot = int(slot);
      }
      if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
        const double ef = s->expert_slot_free[st.expert_hold_slot];
        if (ef > start) {
          start = ef;
          best_pred_node = -1;
          win_src = 4000000u + uint64_t(st.expert_hold_slot);
        }
        held_slot = st.expert_hold_slot;
      }
      if (st.waits_for_copy_slot && st.copy_ring_slot >= 0) {
        // Section 3 copy ring: the chunk's upload starts only when its slot
        // is free; the slot frees only when the scan consumes it (released
        // by the consumer stage's mask below), NOT when the upload finishes.
        // The stall vs the H2D queue's own readiness is the slot-wait gap
        // (time more slots would save), even where a same-slot DAG edge
        // also orders the chunk after its releaser.
        auto& ring = s->copy_slots;
        ring.grow_for(st.copy_ring_slot);
        const double free_at = ring.free_at[size_t(st.copy_ring_slot)];
        // Stall vs the H2D queue's own readiness (ram-shared collapses it
        // onto t_ram; resource_now resolves the right clock).
        const double queue_ready = resource_now(interfaces::WorkStage::Device::pcie_h2d);
        if (free_at > queue_ready + 1e-12) {
          copy_slot_wait_ms += free_at - queue_ready;
        }
        if (free_at > start) {
          copy_slot_wait_ms += free_at - start;
          start = free_at;
          best_pred_node = -1;
          win_src = 5000000u + uint64_t(st.copy_ring_slot);
        }
        ring.occupy(st.copy_ring_slot);
      }      if (record_affine != nullptr) {
        if (start < -1e-9) all_started_ge_0 = false;
        record_affine->push_back(ScheduleScratch::StageSeg{w, st_seg_lo, st_seg_hi, st_seg_tag});
        hash_mix(win_src);
        hash_mix(uint64_t(st_seg_tag + 17));
        hash_mix(uint64_t(static_cast<int>(st.device) + 31));
        for (unsigned char ch : st.kernel) hash_mix(uint64_t(ch) + 131u);
      }
      double end = start + dur;
      if (!ram_shared && ram_mode == RamContentionMode::aggregate_bandwidth_cap && stage_uses_ram(st.device)) {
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
      starts[size_t(n)] = start;
      crit_pred[size_t(n)] = best_pred_node;
      if (st.waits_for_weight_buffer) {
        // Section 5 item a: record slot_uploaded at DMA completion; DO NOT mark
        // slot_free (slot.consumed) free until the consumer releases it!
        if (size_t(held_slot) < slot_uploaded.size()) {
          slot_uploaded[size_t(held_slot)] = std::max(slot_uploaded[size_t(held_slot)], end);
        }
        resource_advance(st.device, end);
        ends[size_t(n)] = end;
        done[size_t(n)] = 1;
        return true;
      }
      resource_advance(st.device, end);
      if (st.device == Device::gpu) layer_chunk_set(it.layer, it.chunk, end);
      if (st.releases_weight_buffer && it.is_last_subpass_in_group && (!vertical || it.chunk == last_chunk)) {
        const int h = held_find(it.layer, buffer_key(it.chunk));
        if (h >= 0 && size_t(h) < slot_free.size()) {
          slot_free[size_t(h)] = std::max(slot_free[size_t(h)], end);
        }
      }
      if (st.releases_expert_hold && it.is_last_subpass_in_group && (!vertical || it.chunk == last_chunk)) {
        for (int b = 0; b < 3; ++b) {
          if (st.expert_hold_release_mask & (1u << b)) {
            s->expert_slot_free[b] = std::max(s->expert_slot_free[b], end);
          }
        }
      }
      if (st.releases_copy_slot && st.copy_slot_release_mask != 0) {
        s->copy_slots.release_mask(st.copy_slot_release_mask, end);
      }
      ends[size_t(n)] = end;
      done[size_t(n)] = 1;
      return true;
    };

    if (blocks.empty() && ram_mode == RamContentionMode::joint_measured_rates && ram_profile != nullptr) {
      // Section 5 item e: symmetric discrete-event active-set simulation using
      // measured class-specific concurrent CPU+DMA / H2D+D2H service rates.
      const size_t N = items.size();
      auto& nom_dur = s->joint_nom_dur;
      auto& nom_bytes = s->joint_nom_bytes;
      auto& rem_work = s->joint_rem_work;
      auto& solo_rate = s->joint_solo_rate;
      auto& rem_indeg = s->joint_rem_indeg;
      nom_dur.assign(N, 0.0);
      nom_bytes.assign(N, 0.0);
      rem_work.assign(N, 0.0);
      solo_rate.assign(N, 1.0);
      rem_indeg.assign(N, 0);
      for (size_t i = 0; i < N; ++i) {
        const Item& it = items[i];
        const auto& st = *it.stage;
        const int match_rows = st.measurement_rows > 0 ? st.measurement_rows :
            (it.chunk_rows > 0 ? it.chunk_rows : (it.chunk == -1 ? std::max(1, total_rows) : 1));
        const int clo = it.ctx_lo, chi = it.ctx_hi == it.ctx_lo ? it.ctx_lo + 1 : it.ctx_hi;
        const double w = stage_work(st);
        double dur = 0.0;
        double st_noise = 0.0;
        if (!(w > 0) && (st.device == Device::gpu || st.device == Device::cpu)) {
          if (st.needs_sync) {
            if (!is_measured_fixed_cost(speed->sync_ms)) {
              res.fail = "unmeasured scope: fixed cost sync_ms, stage=" + st.stage_id +
                         ", layer=" + std::to_string(it.layer) + ", phase=" + phase_name(phase);
              return res;
            }
            dur = speed->sync_ms.value;
            st_noise = std::max(0.0, speed->sync_ms.spread_ms);
          }
        } else if (st.device == Device::gpu || st.device == Device::cpu) {
          bool wb_found = false;
          double wb_ms = 0, wb_noise_ms = 0;
          int wb_sample_count = 0;
          if (time_source != nullptr) {
            const StageBound sb = time_source->stage_ms(st, w, cpu_threads, match_rows, clo, chi, collect_bounds,
                                                        measured_time_diffs, scope, candidate_id, it.ctx_lo);
            wb_found = sb.ok;
            wb_ms = sb.ms;
            wb_noise_ms = sb.noise_ms;
            wb_sample_count = sb.sample_count;
          } else {
            const WorkBoundResult wb =
                resolve_stage_work_bound(*series_index, st, w, phase, *pkey, it.layer, cpu_threads, match_rows, clo,
                                         chi, measured_time_diffs, *scope, *candidate_id, it.ctx_lo, collect_bounds);
            wb_found = wb.found;
            wb_ms = wb.ms;
            wb_noise_ms = wb.noise_ms;
            wb_sample_count = wb.sample_count;
          }
          if (wb_found) {
            if ((st.bytes > 0 || st.flops > 0 || !st.cpu_items.empty()) && !(wb_ms > 0)) {
              res.fail = "physics contradiction: measured stage reports zero time for nonzero work (stage " +
                         st.stage_id + ", layer " + std::to_string(it.layer) + ")";
              return res;
            }
            if (wb_sample_count < 2) *has_estimates = true;
            dur = wb_ms;
            st_noise = wb_noise_ms;
          } else if (st.device == Device::gpu && st.stage_id == "kv_writeback" && st.kernel.empty() &&
                     !(st.flops > 0)) {
            dur = 0.0;
          } else {
            res.fail = unmeasured_scope_reason(st, it.layer, phase, *pkey, cpu_threads, nullptr);
            return res;
          }
        } else {
          TransferLookupResult tb;
          std::string tfail;
          const std::optional<double> t =
              price_transfer_stage(st, *speed, *series_index, time_source, it.layer, phase, &tfail, collect_bounds,
                                   &tb, measured_time_diffs, scope, candidate_id, it.ctx_lo, peaks);
          if (!t) {
            res.fail = std::move(tfail);
            return res;
          }
          if (tb.has_series && tb.sample_count < 2) *has_estimates = true;
          dur = *t;
          st_noise = tb.noise_ms;
        }
        total_noise_ms += st_noise;
        nom_dur[i] = dur;
        const double rb = stage_uses_ram(st.device) ? stage_ram_bytes(st) : 0.0;
        nom_bytes[i] = rb;
        if (stage_uses_ram(st.device) && rb > 0.0 && dur > 0.0) {
          rem_work[i] = rb;
          solo_rate[i] = rb / dur;
        } else {
          rem_work[i] = dur;
          solo_rate[i] = 1.0;
        }
        rem_indeg[i] = pred_offsets[i + 1] - pred_offsets[i];
      }

      auto& ready_q = s->joint_ready_q;
      for (auto& q : ready_q) q.clear();
      std::array<int, 6> active{-1, -1, -1, -1, -1, -1};
      double dev_ready_t[6] = {t_gpu, t_cpu, t_h2d, t_d2h, t_disk, t_host};
      double t = std::min({t_gpu, t_cpu, t_h2d, t_d2h, t_disk, t_host});
      if (!std::isfinite(t) || t < 0.0) t = 0.0;
      auto push_ready = [&](int idx) {
        const int d = static_cast<int>(items[size_t(idx)].stage->device);
        ready_q[size_t(d)].push_back(idx);
      };
      for (size_t i = 0; i < N; ++i) {
        if (rem_indeg[i] == 0) push_ready(int(i));
      }
      auto node_release_t = [&](int idx) -> double {
        const Item& it = items[size_t(idx)];
        const auto& st = *it.stage;
        const int d = static_cast<int>(st.device);
        double r = dev_ready_t[d];
        if (size_t(idx) < s->item_min_start.size()) r = std::max(r, s->item_min_start[size_t(idx)]);
        for (int k = pred_offsets[size_t(idx)]; k < pred_offsets[size_t(idx) + 1]; ++k) {
          r = std::max(r, ends[size_t(pred_edges[size_t(k)])]);
        }
        if (st.waits_for_weight_buffer && !slot_free.empty()) {
          const size_t sl = (it.assigned_slot >= 0) ? (size_t(it.assigned_slot) % slot_free.size()) : 0u;
          r = std::max(r, slot_free[sl]);
          if (st.needs_host_bounce && sl < slot_uploaded.size()) r = std::max(r, slot_uploaded[sl]);
        }
        if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
          r = std::max(r, s->expert_slot_free[st.expert_hold_slot]);
        }
        return r;
      };
      auto complete_node = [&](int idx, double end_t) {
        const Item& it = items[size_t(idx)];
        const auto& st = *it.stage;
        const int d = static_cast<int>(st.device);
        ends[size_t(idx)] = end_t;
        done[size_t(idx)] = 1;
        dev_ready_t[d] = std::max(dev_ready_t[d], end_t);
        if (st.waits_for_weight_buffer && !slot_uploaded.empty()) {
          const size_t sl = (it.assigned_slot >= 0) ? (size_t(it.assigned_slot) % slot_uploaded.size()) : 0u;
          slot_uploaded[sl] = std::max(slot_uploaded[sl], end_t);
        }
        if (st.releases_weight_buffer && it.is_last_subpass_in_group && (!vertical || it.chunk == last_chunk) &&
            !slot_free.empty()) {
          const size_t sl = (it.assigned_slot >= 0) ? (size_t(it.assigned_slot) % slot_free.size()) : 0u;
          slot_free[sl] = std::max(slot_free[sl], end_t);
        }
        if (st.releases_expert_hold && it.is_last_subpass_in_group && (!vertical || it.chunk == last_chunk)) {
          for (int b = 0; b < 3; ++b) {
            if (st.expert_hold_release_mask & (1u << b)) {
              s->expert_slot_free[b] = std::max(s->expert_slot_free[b], end_t);
            }
          }
        }
        for (int k = s->succ_offsets[size_t(idx)]; k < s->succ_offsets[size_t(idx) + 1]; ++k) {
          const int v = s->succ_edges[size_t(k)];
          if (--rem_indeg[size_t(v)] == 0) push_ready(v);
        }
      };

      size_t completed = 0;
      const auto& prof = *ram_profile;
      while (completed < N) {
        double next_rel = std::numeric_limits<double>::infinity();
        bool started_any_zero = true;
        while (started_any_zero) {
          started_any_zero = false;
          next_rel = std::numeric_limits<double>::infinity();
          for (int d = 0; d < 6; ++d) {
            if (active[size_t(d)] >= 0 || ready_q[size_t(d)].empty()) continue;
            // Pick earliest ready node on device d (tie-break by seq).
            size_t best_pos = 0;
            double best_r = node_release_t(ready_q[size_t(d)][0]);
            int best_seq = items[size_t(ready_q[size_t(d)][0])].seq;
            for (size_t q = 1; q < ready_q[size_t(d)].size(); ++q) {
              const int cand = ready_q[size_t(d)][q];
              const double cr = node_release_t(cand);
              const int cseq = items[size_t(cand)].seq;
              if (cr < best_r - 1e-12 || (std::fabs(cr - best_r) <= 1e-12 && cseq < best_seq)) {
                best_pos = q;
                best_r = cr;
                best_seq = cseq;
              }
            }
            if (best_r <= t + 1e-12) {
              const int u = ready_q[size_t(d)][best_pos];
              ready_q[size_t(d)].erase(ready_q[size_t(d)].begin() + ptrdiff_t(best_pos));
              starts[size_t(u)] = t;
              if (rem_work[size_t(u)] <= 1e-12) {
                complete_node(u, t);
                ++completed;
                started_any_zero = true;
              } else {
                active[size_t(d)] = u;
              }
            } else {
              next_rel = std::min(next_rel, best_r);
            }
          }
        }
        if (completed >= N) break;
        const bool cpu_on = (active[static_cast<int>(Device::cpu)] >= 0);
        const bool h2d_on = (active[static_cast<int>(Device::pcie_h2d)] >= 0);
        const bool d2h_on = (active[static_cast<int>(Device::pcie_d2h)] >= 0);
        bool any_active = false;
        double eff_rate[6] = {1, 1, 1, 1, 1, 1};
        double min_dt = std::isfinite(next_rel) ? std::max(0.0, next_rel - t) : std::numeric_limits<double>::infinity();
        for (int d = 0; d < 6; ++d) {
          const int u = active[size_t(d)];
          if (u < 0) continue;
          any_active = true;
          double rate = solo_rate[size_t(u)];
          const bool has_bytes = nom_bytes[size_t(u)] > 0.0 && nom_dur[size_t(u)] > 0.0;
          if (d == static_cast<int>(Device::cpu) && (h2d_on || d2h_on)) {
            if (has_bytes && prof.concurrent_cpu_bytes_per_ms > 0.0) {
              rate = std::min(rate, prof.concurrent_cpu_bytes_per_ms);
            } else if (!has_bytes && prof.cpu_solo_bytes_per_ms > 0.0 && prof.concurrent_cpu_bytes_per_ms > 0.0) {
              rate = std::min(1.0, prof.concurrent_cpu_bytes_per_ms / prof.cpu_solo_bytes_per_ms);
            }
          } else if (d == static_cast<int>(Device::pcie_h2d)) {
            if (cpu_on && prof.concurrent_dma_h2d_bytes_per_ms > 0.0) {
              rate = has_bytes ? std::min(rate, prof.concurrent_dma_h2d_bytes_per_ms)
                               : (prof.dma_h2d_solo_bytes_per_ms > 0.0
                                      ? std::min(rate, prof.concurrent_dma_h2d_bytes_per_ms / prof.dma_h2d_solo_bytes_per_ms)
                                      : rate);
            }
            if (d2h_on && prof.concurrent_h2d_with_d2h_bytes_per_ms > 0.0) {
              rate = has_bytes ? std::min(rate, prof.concurrent_h2d_with_d2h_bytes_per_ms)
                               : (prof.dma_h2d_solo_bytes_per_ms > 0.0
                                      ? std::min(rate, prof.concurrent_h2d_with_d2h_bytes_per_ms / prof.dma_h2d_solo_bytes_per_ms)
                                      : rate);
            }
          } else if (d == static_cast<int>(Device::pcie_d2h)) {
            if (cpu_on && prof.concurrent_dma_d2h_bytes_per_ms > 0.0) {
              rate = has_bytes ? std::min(rate, prof.concurrent_dma_d2h_bytes_per_ms)
                               : (prof.dma_d2h_solo_bytes_per_ms > 0.0
                                      ? std::min(rate, prof.concurrent_dma_d2h_bytes_per_ms / prof.dma_d2h_solo_bytes_per_ms)
                                      : rate);
            }
            if (h2d_on && prof.concurrent_d2h_with_h2d_bytes_per_ms > 0.0) {
              rate = has_bytes ? std::min(rate, prof.concurrent_d2h_with_h2d_bytes_per_ms)
                               : (prof.dma_d2h_solo_bytes_per_ms > 0.0
                                      ? std::min(rate, prof.concurrent_d2h_with_h2d_bytes_per_ms / prof.dma_d2h_solo_bytes_per_ms)
                                      : rate);
            }
          }
          if (!(rate > 0.0)) rate = solo_rate[size_t(u)];
          eff_rate[d] = rate;
          min_dt = std::min(min_dt, rem_work[size_t(u)] / rate);
        }
        if (!any_active) {
          if (!std::isfinite(next_rel)) {
            res.fail = "invalid stage graph: deadlock in concurrent RAM schedule";
            return res;
          }
          t = next_rel;
          continue;
        }
        if (collect_trace && min_dt > 1e-12 && (int(cpu_on) + int(h2d_on) + int(d2h_on) >= 2)) {
          if (!ram_overlaps.empty() && std::fabs(ram_overlaps.back().end_ms - t) <= 1e-9 &&
              ram_overlaps.back().cpu_active == cpu_on && ram_overlaps.back().h2d_active == h2d_on &&
              ram_overlaps.back().d2h_active == d2h_on) {
            ram_overlaps.back().end_ms = t + min_dt;
          } else {
            ram_overlaps.push_back(RamOverlapInterval{t, t + min_dt, cpu_on, h2d_on, d2h_on});
          }
        }
        t += min_dt;
        for (int d = 0; d < 6; ++d) {
          const int u = active[size_t(d)];
          if (u < 0) continue;
          rem_work[size_t(u)] -= eff_rate[d] * min_dt;
          if (rem_work[size_t(u)] <= 1e-9 * std::max(1.0, nom_bytes[size_t(u)] > 0 ? nom_bytes[size_t(u)] : nom_dur[size_t(u)])) {
            active[size_t(d)] = -1;
            complete_node(u, t);
            ++completed;
          }
        }
      }
      t_gpu = std::max(t_gpu, dev_ready_t[static_cast<int>(Device::gpu)]);
      t_cpu = std::max(t_cpu, dev_ready_t[static_cast<int>(Device::cpu)]);
      t_h2d = std::max(t_h2d, dev_ready_t[static_cast<int>(Device::pcie_h2d)]);
      t_d2h = std::max(t_d2h, dev_ready_t[static_cast<int>(Device::pcie_d2h)]);
      t_disk = std::max(t_disk, dev_ready_t[static_cast<int>(Device::disk)]);
      t_host = std::max(t_host, dev_ready_t[static_cast<int>(Device::host_ram_stage)]);
    } else if (blocks.empty()) {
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
    if (collect_trace) {
      std::vector<char> on_crit(items.size(), 0);
      if (!items.empty()) {
        int cur = int(finish_idx);
        for (size_t guard = 0; guard < items.size() && cur >= 0; ++guard) {
          on_crit[size_t(cur)] = 1;
          int next_p = crit_pred[size_t(cur)];
          if (next_p < 0) {
            // Reconstruct tight predecessor (within 1e-9) for trace under joint_measured_rates too.
            const double st_cur = starts[size_t(cur)];
            const int pb = pred_offsets[size_t(cur)];
            const int pe = pred_offsets[size_t(cur) + 1];
            for (int k = pb; k < pe; ++k) {
              const int p = pred_edges[size_t(k)];
              if (std::fabs(ends[size_t(p)] - st_cur) <= 1e-7) {
                next_p = p;
                break;
              }
            }
          }
          cur = next_p;
        }
      }
      event_trace.reserve(items.size());
      for (size_t i = 0; i < items.size(); ++i) {
        const Item& it = items[i];
        const auto& st = *it.stage;
        const bool is_xfer = (st.device == Device::pcie_h2d || st.device == Device::pcie_d2h ||
                              st.device == Device::disk || st.device == Device::host_ram_stage);
        ScheduledEventTrace ev;
        ev.layer = it.layer;
        ev.chunk = it.chunk;
        ev.group_id = group_id;
        ev.stage_idx = it.stage_idx;
        ev.stage_id = st.stage_id;
        ev.device = st.device;
        ev.slot = it.assigned_slot;
        ev.start_ms = starts[i];
        ev.end_ms = ends[i];
        ev.bytes = st.bytes;
        ev.is_weight_upload = st.waits_for_weight_buffer;
        ev.is_expert_hold = st.is_expert_hold_upload;
        ev.is_exposed_transfer = is_xfer && (on_crit[i] != 0);
        event_trace.push_back(std::move(ev));
      }
    }
    res.ok = true;
    res.ms = finish;
    res.noise_ms = total_noise_ms;
    res.copy_slot_wait_ms = copy_slot_wait_ms;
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

struct GraphBuildStats {
  int dense_hold_count = 0;
  int expert_hold_count = 0;
  int head_exec_count = 0;
};

// Builds the explicit cross-layer/cross-pass DAG into flat CSR arrays inside
// ScheduleScratch and runs O(N log N) deterministic Kahn's topological sort
// with zero heap allocations once `s` is pre-reserved.
// Section 5 items a, b, d:
// - Binds fixed LayerRing slots across archived blocks (skipping resident nodes),
//   with explicit prior-consumer-release -> next-upload reuse edges and bounce waits.
// - In vertical (layer_by_layer) order, iterates node-outer, balanced-sub-pass-inner
//   matching forward_layer_major, running is_head_last_only only on the last sub-pass.
// - Binds StagingRing<3> held projection slots (0/1/2) across MoE layers with
//   explicit prior-MoE-release -> next-hold-upload edges (pre-router overlap).
bool build_graph(std::span<const ChunkView> chunks, bool vertical, size_t n_weight_slots, std::string* why,
                 ScheduleScratch& s, GraphBuildStats* stats_out = nullptr) {
  s.items.clear();
  s.raw_edges.clear();
  s.topo.clear();
  if (stats_out) *stats_out = {};
  if (chunks.empty() || !chunks.front().layers) return true;
  int seq = 0;
  const size_t n_layers = chunks.front().layers->size();
  const size_t n_chunks = chunks.size();
  const size_t wslots = std::max<size_t>(1, n_weight_slots);

  auto is_group_upload = [](const interfaces::WorkStage& st) {
    return is_upload_group_stage(st) || st.is_expert_hold_upload;
  };
  auto find_upload_idx = [&](size_t layer, size_t stage) -> bool {
    if (layer >= chunks.front().layers->size()) return false;
    const auto& stages = (*chunks.front().layers)[layer].stages;
    return stage < stages.size() && is_group_upload(stages[stage]);
  };

  // Fixed LayerRing slot assignment per archived block (skipping resident layers).
  s.layer_weight_slot.assign(n_layers, -1);
  auto& layer_weight_slot = s.layer_weight_slot;
  int archived_seq = 0;
  for (size_t l = 0; l < n_layers; ++l) {
    for (const auto& st : (*chunks.front().layers)[l].stages) {
      if (st.waits_for_weight_buffer) {
        layer_weight_slot[l] = (st.weight_buffer_slot >= 0) ? (st.weight_buffer_slot % int(wslots))
                                                            : (archived_seq++ % int(wslots));
        break;
      }
    }
  }

  if (vertical) {
    // True forward_layer_major order: outer loop node (layer), inner loop sub-pass.
    for (size_t l = 0; l < n_layers; ++l) {
      const auto& up_stages = (*chunks.front().layers)[l].stages;
      bool counted_dense = false;
      bool counted_expert = false;
      for (size_t si = 0; si < up_stages.size(); ++si) {
        const auto& st = up_stages[si];
        if (!is_group_upload(st)) continue;
        const int aslot = st.is_expert_hold_upload
                              ? st.expert_hold_slot
                              : ((st.waits_for_weight_buffer || st.needs_host_bounce) ? layer_weight_slot[l] : -1);
        s.items.push_back({int(l), -1, int(si), &st, 0, 0, 0, seq++, aslot, true});
        if (st.waits_for_weight_buffer && !counted_dense) {
          if (stats_out) ++stats_out->dense_hold_count;
          counted_dense = true;
        }
        if (st.is_expert_hold_upload && !counted_expert) {
          if (stats_out) ++stats_out->expert_hold_count;
          counted_expert = true;
        }
      }
      for (size_t ci = 0; ci < n_chunks; ++ci) {
        const auto& c = chunks[ci];
        const bool is_last_sub = (ci + 1 == n_chunks);
        const auto& stages = (*c.layers)[l].stages;
        for (size_t si = 0; si < stages.size(); ++si) {
          const auto& st = stages[si];
          if (is_group_upload(st)) continue;
          if (st.is_head_last_only && !is_last_sub) continue;
          if (st.is_head_last_only && stats_out) ++stats_out->head_exec_count;
          const int aslot = st.releases_weight_buffer ? layer_weight_slot[l] : -1;
          s.items.push_back({int(l), c.chunk, int(si), &st, c.ctx_lo, c.ctx_hi, c.rows, seq++, aslot, is_last_sub});
        }
      }
    }
  } else {
    // Pass-major order: outer loop pass, inner loop layer.
    int p_archived = 0;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
      const auto& c = chunks[ci];
      for (size_t l = 0; l < c.layers->size(); ++l) {
        int pass_layer_slot = -1;
        for (const auto& st : (*c.layers)[l].stages) {
          if (st.waits_for_weight_buffer) {
            pass_layer_slot = (st.weight_buffer_slot >= 0) ? (st.weight_buffer_slot % int(wslots))
                                                           : (p_archived++ % int(wslots));
            break;
          }
        }
        bool counted_dense = false;
        bool counted_expert = false;
        for (size_t si = 0; si < (*c.layers)[l].stages.size(); ++si) {
          const auto& st = (*c.layers)[l].stages[si];
          if (st.is_head_last_only && stats_out) ++stats_out->head_exec_count;
          if (st.waits_for_weight_buffer && !counted_dense) {
            if (stats_out) ++stats_out->dense_hold_count;
            counted_dense = true;
          }
          if (st.is_expert_hold_upload && !counted_expert) {
            if (stats_out) ++stats_out->expert_hold_count;
            counted_expert = true;
          }
          const int aslot = st.is_expert_hold_upload
                                ? st.expert_hold_slot
                                : ((st.waits_for_weight_buffer || st.releases_weight_buffer || st.needs_host_bounce)
                                       ? pass_layer_slot
                                       : -1);
          s.items.push_back({int(l), c.chunk, int(si), &st, c.ctx_lo, c.ctx_hi, c.rows, seq++, aslot, true});
        }
      }
    }
  }
  const size_t n_items = s.items.size();
  const size_t n_slots_grid = n_chunks + (vertical ? 1 : 0);
  const size_t grid_cells = n_slots_grid * n_layers;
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
    const int cur_ci = slot_of_chunk(it.chunk);
    if (cur_ci > 0 && cur_ci < int(n_chunks) && is_kv_visible_attn(*it.stage)) {
      const int prev_sl = cur_ci - 1;
      if (it.layer >= 0 && size_t(it.layer) < n_layers) {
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
      if (sl >= 0 && sl < int(n_chunks)) {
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

  // Section 5 item b: in layer_by_layer order, sub-pass j of layer l runs after
  // sub-pass j-1 of layer l on the compute stream (forward_layer_major's run_subs).
  if (vertical && n_chunks > 1) {
    for (size_t l = 0; l < n_layers; ++l) {
      for (size_t ci = 1; ci < n_chunks; ++ci) {
        const size_t prev_cell = (ci - 1) * n_layers + l;
        const size_t cur_cell = ci * n_layers + l;
        const int plo = s.prev_layer_gpu_offsets[prev_cell];
        const int phi = s.prev_layer_gpu_nodes[prev_cell];
        const int clo = s.prev_layer_gpu_offsets[cur_cell];
        const int chi = s.prev_layer_gpu_nodes[cur_cell];
        if (plo < 0 || clo < 0) continue;
        int prev_last_gpu = -1;
        for (int j = plo; j < phi; ++j) {
          if (s.items[size_t(j)].stage->device == interfaces::WorkStage::Device::gpu) prev_last_gpu = j;
        }
        int cur_first_gpu = -1;
        for (int j = clo; j < chi; ++j) {
          if (s.items[size_t(j)].stage->device == interfaces::WorkStage::Device::gpu) {
            cur_first_gpu = j;
            break;
          }
        }
        if (prev_last_gpu >= 0 && cur_first_gpu >= 0) add_edge(prev_last_gpu, cur_first_gpu);
      }
    }
  }

  // Section 5 items a & d: explicit fixed-slot release -> reuse edges and copy-stream FIFO!
  // Dense LayerRing slots (size wslots): third DMA on slot s MUST wait for first consumer's release of slot s.
  s.last_slot_upload.assign(wslots, -1);
  auto& last_slot_upload = s.last_slot_upload;
  if (s.last_slot_releases.size() < wslots) s.last_slot_releases.resize(wslots);
  for (size_t sl = 0; sl < wslots; ++sl) s.last_slot_releases[sl].clear();
  auto& last_slot_releases = s.last_slot_releases;
  int last_dense_copy_node = -1;
  // StagingRing<3> held projection slots (0=gate, 1=down, 2=up): next MoE hold waits on prior MoE release.
  for (auto& v : s.last_expert_releases) v.clear();
  auto& last_expert_releases = s.last_expert_releases;
  auto collect_layer_releases = [&](int layer, int chunk_slot_filter, bool expert_hold, std::vector<int>& rels) {
    rels.clear();
    for (size_t k = 0; k < n_items; ++k) {
      const Item& it = s.items[k];
      if (it.layer != layer) continue;
      if (!it.is_last_subpass_in_group) continue;
      if (chunk_slot_filter >= 0 && slot_of_chunk(it.chunk) != chunk_slot_filter) continue;
      if (!expert_hold && it.stage->releases_weight_buffer) rels.push_back(int(k));
      if (expert_hold && it.stage->releases_expert_hold) rels.push_back(int(k));
    }
  };
  for (size_t i = 0; i < n_items; ++i) {
    const Item& it = s.items[i];
    const auto& st = *it.stage;
    if (st.needs_host_bounce && st.device == interfaces::WorkStage::Device::host_ram_stage && it.assigned_slot >= 0) {
      const size_t sl = size_t(it.assigned_slot) % wslots;
      if (last_slot_upload[sl] >= 0) add_edge(last_slot_upload[sl], int(i));
    }
    if (st.waits_for_weight_buffer && it.assigned_slot >= 0) {
      const size_t sl = size_t(it.assigned_slot) % wslots;
      if (last_dense_copy_node >= 0) add_edge(last_dense_copy_node, int(i));
      if (!last_slot_releases[sl].empty()) {
        for (int rnode : last_slot_releases[sl]) add_edge(rnode, int(i));
      } else if (last_slot_upload[sl] >= 0) {
        add_edge(last_slot_upload[sl], int(i));
      }
      last_slot_upload[sl] = int(i);
      last_dense_copy_node = int(i);
      const int cfilter = vertical ? -1 : slot_of_chunk(it.chunk);
      collect_layer_releases(it.layer, cfilter, /*expert_hold=*/false, last_slot_releases[sl]);
    }
    if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
      const size_t es = size_t(st.expert_hold_slot);
      for (int rnode : last_expert_releases[es]) add_edge(rnode, int(i));
      const int cfilter = vertical ? -1 : slot_of_chunk(it.chunk);
      collect_layer_releases(it.layer, cfilter, /*expert_hold=*/true, s.scratch_rels);
      last_expert_releases[es].clear();
      for (int rnode : s.scratch_rels) {
        if (s.items[size_t(rnode)].stage->expert_hold_release_mask & (1u << es)) {
          last_expert_releases[es].push_back(rnode);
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
                                size_t n_weight_slots, int& archived_slot_cursor, std::string* why,
                                ScheduleScratch& s) {
  s.items.clear();
  s.raw_edges.clear();
  s.topo.clear();
  s.item_min_start.clear();
  int seq = 0;
  const size_t n_layers = chunk.layers ? chunk.layers->size() : 0;
  const size_t wslots = std::max<size_t>(1, n_weight_slots);
  for (size_t l = 0; l < n_layers; ++l) {
    const auto& stages = (*chunk.layers)[l].stages;
    int layer_slot = -1;
    for (const auto& st : stages) {
      if (st.waits_for_weight_buffer) {
        layer_slot = (st.weight_buffer_slot >= 0) ? (st.weight_buffer_slot % int(wslots))
                                                  : (archived_slot_cursor++ % int(wslots));
        break;
      }
    }
    for (size_t si = 0; si < stages.size(); ++si) {
      const auto& st = stages[si];
      const bool is_up = is_upload_group_stage(st) || st.is_expert_hold_upload;
      const int aslot = st.is_expert_hold_upload
                            ? st.expert_hold_slot
                            : ((st.waits_for_weight_buffer || st.releases_weight_buffer || st.needs_host_bounce)
                                   ? layer_slot
                                   : -1);
      if (uploads_only) {
        if (!is_up) continue;
        s.items.push_back({int(l), -1, int(si), &st, 0, 0, 0, seq++, aslot, true});
      } else {
        if (vertical && is_up) continue;
        s.items.push_back({int(l), chunk.chunk, int(si), &st, chunk.ctx_lo, chunk.ctx_hi, chunk.rows, seq++, aslot,
                           true});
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
  // Intra-pass fixed-slot release -> reuse edges (Section 5 item a) and StagingRing<3> edges (item d).
  if (!uploads_only) {
    s.last_slot_upload.assign(wslots, -1);
    auto& last_slot_upload = s.last_slot_upload;
    if (s.last_slot_releases.size() < wslots) s.last_slot_releases.resize(wslots);
    for (size_t sl = 0; sl < wslots; ++sl) s.last_slot_releases[sl].clear();
    auto& last_slot_releases = s.last_slot_releases;
    int last_dense_copy_node = -1;
    for (auto& v : s.last_expert_releases) v.clear();
    auto& last_expert_releases = s.last_expert_releases;
    for (size_t i = 0; i < n_items; ++i) {
      const Item& it = s.items[i];
      const auto& st = *it.stage;
      if (st.needs_host_bounce && st.device == interfaces::WorkStage::Device::host_ram_stage && it.assigned_slot >= 0) {
        const size_t sl = size_t(it.assigned_slot) % wslots;
        if (last_slot_upload[sl] >= 0) add_edge(last_slot_upload[sl], int(i));
      }
      if (st.waits_for_weight_buffer && it.assigned_slot >= 0) {
        const size_t sl = size_t(it.assigned_slot) % wslots;
        if (last_dense_copy_node >= 0) add_edge(last_dense_copy_node, int(i));
        if (!last_slot_releases[sl].empty()) {
          for (int rnode : last_slot_releases[sl]) add_edge(rnode, int(i));
        } else if (last_slot_upload[sl] >= 0) {
          add_edge(last_slot_upload[sl], int(i));
        }
        last_slot_upload[sl] = int(i);
        last_dense_copy_node = int(i);
        last_slot_releases[sl].clear();
        const int lo = s.prev_layer_gpu_offsets[size_t(it.layer)];
        const int hi = s.prev_layer_gpu_nodes[size_t(it.layer)];
        if (lo >= 0) {
          for (int j = lo; j < hi; ++j) {
            if (s.items[size_t(j)].stage->releases_weight_buffer) last_slot_releases[sl].push_back(j);
          }
        }
      }
      if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
        const size_t es = size_t(st.expert_hold_slot);
        for (int rnode : last_expert_releases[es]) add_edge(rnode, int(i));
        last_expert_releases[es].clear();
        const int lo = s.prev_layer_gpu_offsets[size_t(it.layer)];
        const int hi = s.prev_layer_gpu_nodes[size_t(it.layer)];
        if (lo >= 0) {
          for (int j = lo; j < hi; ++j) {
            if (s.items[size_t(j)].stage->releases_expert_hold &&
                (s.items[size_t(j)].stage->expert_hold_release_mask & (1u << es))) {
              last_expert_releases[es].push_back(j);
            }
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
                        ScheduleScratch* scratch, bool collect_bounds, const std::string* precomputed_pkey,
                        bool collect_trace, bool require_joint_h2d_d2h) {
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
  bool any_pageable = false;
  for (const auto& c : chunks) {
    for (const auto& lw : *c.layers) {
      for (const auto& st : lw.stages) {
        if (st.waits_for_weight_buffer) needs_buffer = true;
        if (stage_uses_ram(st.device) && !st.pinned_host) any_pageable = true;
      }
    }
  }
  if (needs_buffer && (!buffer_count.has_value() || *buffer_count < 1)) {
    out.reason = "unknown or zero buffer_count: weight streaming requires L2-quoted buffer_count >= 1";
    return out;
  }

  // Section 5e (Scenario B): concurrent H2D+D2H demand (prefill streaming
  // weights/copies up while writing new KV to host) is priced on separate
  // direction clocks. Without a joint profile that is free bidirectional
  // overlap by assumption: flag it, and refuse when the baked state requires
  // measured joint rates instead.
  bool demand_h2d = false;
  bool demand_d2h = false;
  for (const auto& c : chunks) {
    for (const auto& lw : *c.layers) {
      for (const auto& st : lw.stages) {
        if (!(st.bytes > 0.0)) continue;
        if (st.device == interfaces::WorkStage::Device::pcie_h2d) demand_h2d = true;
        if (st.device == interfaces::WorkStage::Device::pcie_d2h) demand_d2h = true;
      }
    }
  }

  const size_t n_slots = size_t(std::max(1, buffer_count.value_or(1)));
  const HostMemoryClass ram_mem_class = any_pageable ? HostMemoryClass::pageable : HostMemoryClass::pinned;
  const ConcurrentRamProfile* ram_prof = find_joint_ram_profile(speed, cpu_threads, ram_mem_class);
  const bool has_shared_ram = is_measured_transfer_rate(speed.shared_ram_bytes_per_ms);
  const RamContentionMode ram_mode = ram_prof != nullptr
                                         ? RamContentionMode::joint_measured_rates
                                         : (has_shared_ram ? RamContentionMode::aggregate_bandwidth_cap
                                                           : RamContentionMode::conservative_serialized);
  out.ram_contention_mode = ram_mode;
  out.bidirectional_h2d_d2h = demand_h2d && demand_d2h;
  out.assumes_free_bidirectional_overlap =
      out.bidirectional_h2d_d2h && ram_mode != RamContentionMode::joint_measured_rates;
  if (out.bidirectional_h2d_d2h && require_joint_h2d_d2h &&
      ram_mode != RamContentionMode::joint_measured_rates) {
    out.reason =
        "unmeasured scope: concurrent H2D+D2H demand without a joint ConcurrentRamProfile (Section 5e: "
        "prefill writing new KV to host while streaming uploads requires measured joint rates, never assumed "
        "free bidirectional overlap)";
    return out;
  }

  ScheduleScratch local_scratch;
  ScheduleScratch& sc = scratch ? *scratch : local_scratch;
  // Copy-ring slots are per-schedule state (like the layer-ring slots below):
  // a fresh schedule starts with every slot free.
  sc.copy_slots.clear();

  // Partition chunks into contiguous outer invocations / groups by group_id.
  // Separate invocations drain completely at each group boundary (Section 5 item b).
  sc.groups.clear();
  for (size_t gi = 0; gi < chunks.size();) {
    size_t gj = gi + 1;
    while (gj < chunks.size() && chunks[gj].group_id == chunks[gi].group_id) ++gj;
    sc.groups.emplace_back(gi, gj);
    gi = gj;
  }
  const auto& groups = sc.groups;

  if (groups.size() > 1) {
    double cur_t = 0.0;
    double total_noise = 0.0;
    bool has_estimates = false;
    bool all_proven = true;
    for (const auto& [gi, gj] : groups) {
      std::span<const ChunkView> grp(chunks.data() + gi, gj - gi);
      sc.ram_used.clear();
      sc.blocks.clear();
      sc.item_min_start.clear();
      sc.slot_free.assign(n_slots, cur_t);
      sc.slot_uploaded.assign(n_slots, cur_t);
      sc.expert_slot_free[0] = sc.expert_slot_free[1] = sc.expert_slot_free[2] = cur_t;
      sc.copy_slots.clear();  // separate invocations drain: all scans done, slots free

      GraphBuildStats gstats;
      std::string why;
      if (!build_graph(grp, vertical, n_slots, &why, sc, &gstats)) {
        out.reason = std::move(why);
        return out;
      }
      sc.node_block.assign(sc.items.size(), -1);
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
      sch.collect_trace = collect_trace;
      sch.group_id = grp.front().group_id;
      sch.measured_time_diffs = measured_time_diffs;
      sch.vertical = vertical;
      sch.last_chunk = grp.back().chunk;
      sch.s = &sc;
      sch.ram_mode = ram_mode;
      sch.ram_profile = ram_prof;
      sch.ram_shared = (ram_mode == RamContentionMode::conservative_serialized);
      sch.ram_bandwidth = has_shared_ram ? speed.shared_ram_bytes_per_ms.value : 0.0;
      sch.total_rows = 0;
      for (const auto& c : grp) sch.total_rows += c.rows;
      sch.phase_ctx = grp.front().ctx_lo;
      sch.t_gpu = sch.t_h2d = sch.t_d2h = sch.t_disk = sch.t_host = sch.t_cpu = sch.t_ram = cur_t;

      ScheduleResult sched = sch.schedule(&has_estimates, &all_proven, /*clear_held=*/true);
      if (!sched.ok) {
        out.reason = std::move(sched.fail);
        return out;
      }
      cur_t = std::max(cur_t, sched.ms);
      total_noise += sched.noise_ms;
      out.copy_slot_wait_ms += sched.copy_slot_wait_ms;
      out.h2d_finish_ms = std::max(out.h2d_finish_ms, sch.t_h2d);
      out.gpu_finish_ms = std::max(out.gpu_finish_ms, sch.t_gpu);
      out.dense_hold_count += gstats.dense_hold_count;
      out.expert_hold_count += gstats.expert_hold_count;
      out.head_exec_count += gstats.head_exec_count;
      ++out.group_drain_count;
      if (collect_bounds) {
        for (auto& b : sch.stage_time_bounds) out.stage_time_bounds.push_back(std::move(b));
      }
      if (collect_trace) {
        for (auto& ev : sch.event_trace) out.events.push_back(std::move(ev));
        for (auto& ov : sch.ram_overlaps) out.ram_overlaps.push_back(ov);
      }
    }
    out.ok = true;
    out.ms = cur_t;
    out.noise_ms = total_noise;
    out.has_estimates = has_estimates;
    out.all_proven = all_proven;
    return out;
  }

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
  sch.collect_trace = collect_trace;
  sch.group_id = chunks.front().group_id;
  sch.measured_time_diffs = measured_time_diffs;
  sch.vertical = vertical;
  sch.last_chunk = chunks.back().chunk;
  sch.s = &sc;
  sch.ram_mode = ram_mode;
  sch.ram_profile = ram_prof;
  sch.ram_shared = (ram_mode == RamContentionMode::conservative_serialized);
  sch.ram_bandwidth = has_shared_ram ? speed.shared_ram_bytes_per_ms.value : 0.0;
  sch.total_rows = 0;
  for (const auto& c : chunks) sch.total_rows += c.rows;
  sch.phase_ctx = chunks.front().ctx_lo;
  sc.slot_free.assign(n_slots, 0.0);
  sc.slot_uploaded.assign(n_slots, 0.0);
  sc.expert_slot_free[0] = sc.expert_slot_free[1] = sc.expert_slot_free[2] = 0.0;

  GraphBuildStats gstats;
  std::string why;
  if (!build_graph(chunks, vertical, n_slots, &why, sc, &gstats)) {
    out.reason = std::move(why);
    return out;
  }
  out.dense_hold_count = gstats.dense_hold_count;
  out.expert_hold_count = gstats.expert_hold_count;
  out.head_exec_count = gstats.head_exec_count;
  out.group_drain_count = 1;

  sc.node_block.assign(sc.items.size(), -1);
  if (!speed.measured_block_ms.empty()) {
    for (const auto& c : chunks) {
      for (size_t l = 0; l < c.layers->size(); ++l) {
        const auto& stages = (*c.layers)[l].stages;
        auto& covered_stages = sc.block_covered_stages;
        covered_stages.clear();
        const MeasuredStageSample* sample =
            match_whole_layer(speed, phase, *pkey_ptr, int(l), c, stages, &covered_stages, cpu_threads);
        if (!sample) continue;
        auto& nodes = sc.block_nodes_scratch;
        nodes.clear();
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
  out.copy_slot_wait_ms = sch.copy_slot_wait_ms;
  out.h2d_finish_ms = sch.t_h2d;
  out.gpu_finish_ms = sch.t_gpu;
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
  if (collect_trace) {
    out.events = std::move(sch.event_trace);
    out.ram_overlaps = std::move(sch.ram_overlaps);
  }
  return out;
}

void streaming_schedule_begin(StreamingSchedule& state, ScheduleScratch& scratch,
                              const OffloadPlan& placement, const std::optional<int>& buffer_count,
                              const SpeedTable& speed, int n_layers, int total_rows, int phase_ctx,
                              int cpu_threads, const bool* forced_keep_dev,
                              const double* forced_prefix_start,
                              const double* forced_prefix_need_bytes,
                              bool require_joint_h2d_d2h) {
  state = StreamingSchedule{};
  state.require_joint_h2d_d2h = require_joint_h2d_d2h;
  state.vertical = (placement.order == interfaces::PrefillOrder::layer_by_layer);
  const ConcurrentRamProfile* prof = find_joint_ram_profile(speed, cpu_threads, HostMemoryClass::pinned);
  const bool has_shared_ram = is_measured_transfer_rate(speed.shared_ram_bytes_per_ms);
  state.ram_mode = prof != nullptr ? RamContentionMode::joint_measured_rates
                                   : (has_shared_ram ? RamContentionMode::aggregate_bandwidth_cap
                                                     : RamContentionMode::conservative_serialized);
  state.ram_shared = (state.ram_mode == RamContentionMode::conservative_serialized);
  state.ram_bandwidth = has_shared_ram ? speed.shared_ram_bytes_per_ms.value : 0.0;
  state.archived_slot_cursor = 0;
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
  scratch.copy_slots.clear();  // fresh unit: every copy-ring slot free
  const size_t n_slots = size_t(std::max(1, buffer_count.value_or(1)));
  scratch.slot_free.assign(n_slots, 0.0);
  scratch.slot_uploaded.assign(n_slots, 0.0);
  scratch.expert_slot_free[0] = scratch.expert_slot_free[1] = scratch.expert_slot_free[2] = 0.0;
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
      // Section 5e: track concurrent H2D+D2H demand across stepped chunks.
      if (st.bytes > 0.0) {
        if (st.device == interfaces::WorkStage::Device::pcie_h2d) state.h2d_demand_seen = true;
        if (st.device == interfaces::WorkStage::Device::pcie_d2h) state.d2h_demand_seen = true;
        if (state.h2d_demand_seen && state.d2h_demand_seen) state.bidirectional_h2d_d2h = true;
      }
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
    sch.ram_mode = state.ram_mode;
    sch.ram_profile = (state.ram_mode == RamContentionMode::joint_measured_rates)
                          ? find_joint_ram_profile(speed, state.cpu_threads, HostMemoryClass::pinned)
                          : nullptr;
    sch.ram_shared = state.ram_shared;
    sch.ram_bandwidth = state.ram_bandwidth;
    sch.archived_slot_cursor = state.archived_slot_cursor;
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
    state.copy_slot_wait_ms += sch.copy_slot_wait_ms;
    state.archived_slot_cursor = sch.archived_slot_cursor;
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
    int dummy_cursor = state.archived_slot_cursor;
    if (!build_streaming_step_graph(chunk, /*vertical=*/true, /*uploads_only=*/true, /*is_first_chunk=*/true,
                                    scratch.slot_free.size(), dummy_cursor, &why, scratch)) {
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
  if (!build_streaming_step_graph(chunk, state.vertical, /*uploads_only=*/false, is_first_chunk,
                                  scratch.slot_free.size(), state.archived_slot_cursor, &why, scratch)) {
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
  int probe_cursor = state.archived_slot_cursor;
  if (!build_streaming_step_graph(chunk, state.vertical, /*uploads_only=*/false, is_first_chunk,
                                  scratch.slot_free.size(), probe_cursor, &why, scratch)) {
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
  sch.ram_mode = state.ram_mode;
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

PassAffineProbe schedule_probe_single_pass_affine(
    const ChunkView& chunk, const OffloadPlan& placement, const std::optional<int>& buffer_count,
    const SpeedTable& speed, const std::vector<LogicalMeasurementSeries>& series_index, WorkPhase phase,
    int cpu_threads, const TimeSource* time_source, ScheduleScratch& scratch,
    const std::string* precomputed_pkey) {
  PassAffineProbe out;
  const std::string pkey_local = precomputed_pkey ? std::string() : make_placement_id(placement);
  const std::string& pkey = precomputed_pkey ? *precomputed_pkey : pkey_local;
  const std::vector<ChunkView> one_chunk{chunk};

  // Build exact single-pass graph using the canonical build_graph.
  const size_t n_slots = std::max<size_t>(1, size_t(buffer_count.value_or(1)));
  std::string why;
  if (!build_graph(one_chunk, placement.order == interfaces::PrefillOrder::layer_by_layer, n_slots, &why, scratch,
                   nullptr)) {
    out.fail_reason = why.empty() ? "invalid stage graph" : why;
    return out;
  }

  // Detect shared-bandwidth allocation or whole-block overrides up front:
  // shared RAM contention only applies when at least one stage in the pass actually touches RAM/CPU/PCIe.
  bool any_ram_stage = false;
  for (const auto& it : scratch.items) {
    if (it.stage && stage_uses_ram(it.stage->device)) {
      any_ram_stage = true;
      break;
    }
  }
  const bool has_concurrent_ram =
      (find_joint_ram_profile(speed, cpu_threads, HostMemoryClass::pinned) != nullptr) ||
      (find_joint_ram_profile(speed, cpu_threads, HostMemoryClass::pageable) != nullptr);
  const bool has_agg_ram = is_measured_transfer_rate(speed.shared_ram_bytes_per_ms);
  const bool ram_shared = !any_ram_stage || (!has_agg_ram && !has_concurrent_ram);

  // Check if a whole-block override applies to this single pass.
  bool block_override = false;
  if (!speed.measured_block_ms.empty()) {
    PassShape ps;
    ps.context_pos = chunk.ctx_lo;
    ps.rows = chunk.rows;
    ps.phase = phase;
    ps.group_id = chunk.group_id;
    const int n_layers = chunk.layers ? int(chunk.layers->size()) : 0;
    struct LoaderCtx {
      const std::vector<interfaces::LayerWork>* layers;
    } lctx{chunk.layers};
    auto loader = [](void* raw, size_t pi) -> const std::vector<interfaces::LayerWork>* {
      return pi == 0 ? static_cast<LoaderCtx*>(raw)->layers : nullptr;
    };
    block_override = has_matching_measured_block(speed, placement, &pkey, n_layers, cpu_threads,
                                                 std::span<const PassShape>(&ps, 1), loader, &lctx, nullptr);
  }

  if (!ram_shared || block_override) {
    PhasePrice priced = price_chunks(one_chunk, placement, buffer_count, speed, series_index, /*peaks=*/nullptr,
                                     phase, "probe", "probe", cpu_threads, /*diffs=*/nullptr, time_source, &scratch,
                                     /*collect_bounds=*/false, &pkey, /*collect_trace=*/false);
    if (!priced.ok) {
      out.fail_reason = priced.reason;
      return out;
    }
    out.ok = true;
    out.ms = priced.ms;
    out.noise_ms = priced.noise_ms;
    out.has_estimates = priced.has_estimates;
    out.all_proven = priced.all_proven;
    out.self_contained = (placement.order == interfaces::PrefillOrder::pass_by_pass) &&
                         (!any_ram_stage || (!has_agg_ram && !has_concurrent_ram));
    out.affine_eligible = false;
    return out;
  }

  scratch.slot_free.assign(n_slots, 0.0);
  scratch.slot_uploaded.assign(n_slots, 0.0);
  scratch.expert_slot_free[0] = scratch.expert_slot_free[1] = scratch.expert_slot_free[2] = 0.0;
  scratch.item_min_start.clear();
  scratch.ram_used.clear();
  scratch.affine_a.clear();
  scratch.node_block.assign(scratch.items.size(), -1);
  scratch.blocks.clear();

  static const std::string kProbeTag = "probe";
  bool has_est = false;
  bool all_prov = true;
  Scheduler sch;
  sch.speed = &speed;
  sch.series_index = &series_index;
  sch.peaks = nullptr;
  sch.time_source = time_source;
  sch.phase = phase;
  sch.pkey = &pkey;
  sch.candidate_id = &kProbeTag;
  sch.scope = &kProbeTag;
  sch.cpu_threads = cpu_threads;
  sch.total_rows = std::max(1, chunk.rows);
  sch.phase_ctx = chunk.ctx_lo;
  sch.vertical = (placement.order == interfaces::PrefillOrder::layer_by_layer);
  sch.last_chunk = chunk.chunk;
  sch.ram_shared = true;
  sch.ram_mode = RamContentionMode::conservative_serialized;
  sch.ram_bandwidth = 0.0;
  sch.collect_bounds = false;
  sch.collect_trace = false;
  sch.record_affine = &scratch.affine_a;
  sch.s = &scratch;
  sch.t_gpu = 0.0;
  sch.t_cpu = 0.0;
  sch.t_h2d = 0.0;
  sch.t_d2h = 0.0;
  sch.t_disk = 0.0;
  sch.t_host = 0.0;
  sch.t_ram = 0.0;

  const ScheduleResult res = sch.schedule(&has_est, &all_prov, /*clear_held=*/true);
  if (!res.ok) {
    out.fail_reason = res.fail;
    return out;
  }

  const size_t N = scratch.topo.size();
  out.ok = true;
  out.ms = res.ms;
  out.noise_ms = res.noise_ms;
  out.has_estimates = has_est;
  out.all_proven = all_prov;

  double max_kv_end = -1e9;
  for (size_t i = 0; i < scratch.items.size(); ++i) {
    if (scratch.items[i].stage->writes_kv_for_next_pass) {
      max_kv_end = std::max(max_kv_end, scratch.ends[i]);
    }
  }
  double max_slot_end = -1e9;
  for (double sf : scratch.slot_free) max_slot_end = std::max(max_slot_end, sf);
  const double max_other =
      std::max({sch.t_cpu, sch.t_h2d, sch.t_d2h, sch.t_disk, sch.t_host, sch.t_ram, max_kv_end, max_slot_end});
  out.self_contained = (placement.order == interfaces::PrefillOrder::pass_by_pass) &&
                       sch.all_started_ge_0 && !sch.any_waited_buf && !sch.any_ram_contention &&
                       std::fabs(res.ms - sch.t_gpu) <= 1e-12 * std::max(1.0, res.ms) &&
                       max_other <= sch.t_gpu + 1e-12 * std::max(1.0, sch.t_gpu);

  // Build topo-reindexed events and augmented fixed DAG (static + resource + slot edges).
  std::vector<int> orig_to_topo(scratch.items.size(), -1);
  out.events.resize(N);
  for (size_t ti = 0; ti < N; ++ti) {
    const int orig = scratch.topo[ti];
    orig_to_topo[size_t(orig)] = int(ti);
    const auto& it = scratch.items[size_t(orig)];
    const auto& st = *it.stage;
    PassAffineProbe::EventInfo ev;
    ev.layer = it.layer;
    ev.stage_idx = it.stage_idx;
    ev.device = static_cast<int>(st.device);
    ev.slot = it.assigned_slot;
    ev.start = scratch.starts[size_t(orig)];
    ev.end = scratch.ends[size_t(orig)];
    ev.dur = std::max(0.0, ev.end - ev.start);
    if (ti < scratch.affine_a.size()) {
      ev.work = scratch.affine_a[ti].work;
      ev.seg_w_lo = scratch.affine_a[ti].seg_w_lo;
      ev.seg_w_hi = scratch.affine_a[ti].seg_w_hi;
      ev.seg_tag = scratch.affine_a[ti].seg_tag;
    }
    using Dev = interfaces::WorkStage::Device;
    ev.is_transfer = (st.device == Dev::pcie_h2d || st.device == Dev::pcie_d2h ||
                      st.device == Dev::disk || st.device == Dev::host_ram_stage);
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](uint64_t v) {
      h ^= v;
      h *= 1099511628211ull;
    };
    mix(uint64_t(ev.device + 7));
    mix(uint64_t(int(st.precision) + 31));
    mix(uint64_t(st.pinned_host ? 1 : 0));
    for (unsigned char ch : st.kernel) mix(uint64_t(ch) + 131u);
    for (unsigned char ch : st.stage_id) mix(uint64_t(ch) + 257u);
    ev.scope_hash = h;
    out.events[ti] = ev;
  }

  // Static DAG edges.
  for (const auto& [u_orig, v_orig] : scratch.raw_edges) {
    const int u = orig_to_topo[size_t(u_orig)];
    const int v = orig_to_topo[size_t(v_orig)];
    if (u >= 0 && v >= 0 && u < v) out.edges.emplace_back(u, v);
  }
  // Fixed resource edges in topo order (device FIFO, conservative serialized RAM, LayerRing & StagingRing slots).
  int last_dev[6] = {-1, -1, -1, -1, -1, -1};
  int last_ram = -1;
  std::vector<int> last_slot_upload(n_slots, -1);
  std::vector<int> last_slot_release(n_slots, -1);
  int last_expert_release[3] = {-1, -1, -1};
  for (size_t ti = 0; ti < N; ++ti) {
    const int orig = scratch.topo[ti];
    const auto& it = scratch.items[size_t(orig)];
    const auto& st = *it.stage;
    const int d = static_cast<int>(st.device);
    if (d >= 0 && d < 6) {
      if (last_dev[d] >= 0) out.edges.emplace_back(last_dev[d], int(ti));
      last_dev[d] = int(ti);
    }
    if (stage_uses_ram(st.device)) {
      if (last_ram >= 0) out.edges.emplace_back(last_ram, int(ti));
      last_ram = int(ti);
    }
    if (st.needs_host_bounce && st.device == interfaces::WorkStage::Device::host_ram_stage && n_slots > 0) {
      const size_t sl = (it.assigned_slot >= 0) ? (size_t(it.assigned_slot) % n_slots) : 0u;
      if (last_slot_upload[sl] >= 0) out.edges.emplace_back(last_slot_upload[sl], int(ti));
    }
    if (st.waits_for_weight_buffer && n_slots > 0) {
      const size_t sl = (it.assigned_slot >= 0) ? (size_t(it.assigned_slot) % n_slots) : 0u;
      if (last_slot_release[sl] >= 0) out.edges.emplace_back(last_slot_release[sl], int(ti));
      if (st.needs_host_bounce && last_slot_upload[sl] >= 0) out.edges.emplace_back(last_slot_upload[sl], int(ti));
      last_slot_upload[sl] = int(ti);
    }
    if (st.releases_weight_buffer && it.is_last_subpass_in_group && n_slots > 0) {
      const size_t sl = (it.assigned_slot >= 0) ? (size_t(it.assigned_slot) % n_slots) : 0u;
      last_slot_release[sl] = int(ti);
    }
    if (st.is_expert_hold_upload && st.expert_hold_slot >= 0 && st.expert_hold_slot < 3) {
      if (last_expert_release[st.expert_hold_slot] >= 0) {
        out.edges.emplace_back(last_expert_release[st.expert_hold_slot], int(ti));
      }
    }
    if (st.releases_expert_hold && it.is_last_subpass_in_group) {
      for (int b = 0; b < 3; ++b) {
        if (st.expert_hold_release_mask & (1u << b)) last_expert_release[b] = int(ti);
      }
    }
  }
  std::sort(out.edges.begin(), out.edges.end());
  out.edges.erase(std::unique(out.edges.begin(), out.edges.end()), out.edges.end());

  // Self-verifying forward & backward longest-path DP on the augmented fixed DAG.
  std::vector<double> fwd_start(N, 0.0), fwd_end(N, 0.0);
  std::vector<std::vector<int>> preds(N), succs(N);
  for (size_t e = 0; e < out.edges.size(); ++e) {
    const auto [u, v] = out.edges[e];
    preds[size_t(v)].push_back(u);
    succs[size_t(u)].push_back(v);
  }
  double dag_ms = 0.0;
  for (size_t i = 0; i < N; ++i) {
    double s_t = 0.0;
    for (int u : preds[i]) s_t = std::max(s_t, fwd_end[size_t(u)]);
    fwd_start[i] = s_t;
    fwd_end[i] = s_t + out.events[i].dur;
    dag_ms = std::max(dag_ms, fwd_end[i]);
    // Record two-way fork-join statistics when a node joins two distinct devices.
    if (preds[i].size() >= 2) {
      int best_u = -1, second_u = -1;
      for (int u : preds[i]) {
        if (best_u < 0 || fwd_end[size_t(u)] > fwd_end[size_t(best_u)]) {
          second_u = best_u;
          best_u = u;
        } else if (second_u < 0 || fwd_end[size_t(u)] > fwd_end[size_t(second_u)]) {
          second_u = u;
        }
      }
      if (best_u >= 0 && second_u >= 0 && out.events[size_t(best_u)].device != out.events[size_t(second_u)].device) {
        PassAffineProbe::JoinBranchSample jb;
        jb.layer = out.events[i].layer;
        jb.stage_idx = out.events[i].stage_idx;
        jb.dev_x = out.events[size_t(best_u)].device;
        jb.dev_y = out.events[size_t(second_u)].device;
        jb.x_ms = fwd_end[size_t(best_u)];
        jb.y_ms = fwd_end[size_t(second_u)];
        out.joins.push_back(jb);
      }
    }
  }
  const double tol = 1e-9 * std::max(1.0, std::max(res.ms, dag_ms));
  const bool dag_matches = (std::fabs(dag_ms - res.ms) <= tol);
  out.affine_eligible = dag_matches && (N > 0);
  if (!dag_matches || N == 0) return out;

  std::vector<double> bwd_start(N, res.ms), bwd_end(N, res.ms);
  for (size_t idx = N; idx > 0; --idx) {
    const size_t i = idx - 1;
    double e_t = res.ms;
    for (int v : succs[i]) e_t = std::min(e_t, bwd_start[size_t(v)]);
    bwd_end[i] = e_t;
    bwd_start[i] = e_t - out.events[i].dur;
  }

  out.node_tight.assign(N, 0);
  out.node_is_crit_source.assign(N, 0);
  out.node_is_crit_sink.assign(N, 0);
  for (size_t i = 0; i < N; ++i) {
    const bool tight = std::fabs(fwd_start[i] - bwd_start[i]) <= tol;
    out.node_tight[i] = tight ? 1 : 0;
    out.node_is_crit_source[i] = (tight && fwd_start[i] <= tol) ? 1 : 0;
    out.node_is_crit_sink[i] = (tight && std::fabs(fwd_end[i] - res.ms) <= tol) ? 1 : 0;
    if (tight && out.events[i].is_transfer) out.events[i].is_exposed_transfer = true;
  }
  out.edge_tight.assign(out.edges.size(), 0);
  for (size_t e = 0; e < out.edges.size(); ++e) {
    const auto [u, v] = out.edges[e];
    if (out.node_tight[size_t(u)] && out.node_tight[size_t(v)] &&
        std::fabs(fwd_end[size_t(u)] - fwd_start[size_t(v)]) <= tol) {
      out.edge_tight[e] = 1;
    }
  }
  // Extract one canonical source-to-sink witness path.
  int cur = -1;
  for (size_t i = 0; i < N; ++i) {
    if (out.node_is_crit_sink[i]) {
      cur = int(i);
      break;
    }
  }
  while (cur >= 0) {
    out.witness_nodes.push_back(cur);
    if (out.node_is_crit_source[size_t(cur)]) break;
    int prev = -1;
    for (int u : preds[size_t(cur)]) {
      if (out.node_tight[size_t(u)] && std::fabs(fwd_end[size_t(u)] - fwd_start[size_t(cur)]) <= tol) {
        prev = u;
        break;
      }
    }
    cur = prev;
  }
  std::reverse(out.witness_nodes.begin(), out.witness_nodes.end());
  return out;
}

PhasePrice streaming_schedule_finish(StreamingSchedule& state) {
  PhasePrice out;
  if (state.failed) {
    out.reason = state.fail_reason.empty() ? "streaming schedule failed" : state.fail_reason;
    return out;
  }
  out.bidirectional_h2d_d2h = state.bidirectional_h2d_d2h;
  out.assumes_free_bidirectional_overlap =
      out.bidirectional_h2d_d2h && state.ram_mode != RamContentionMode::joint_measured_rates;
  if (out.bidirectional_h2d_d2h && state.require_joint_h2d_d2h &&
      state.ram_mode != RamContentionMode::joint_measured_rates) {
    out.reason =
        "unmeasured scope: concurrent H2D+D2H demand without a joint ConcurrentRamProfile (Section 5e: "
        "prefill writing new KV to host while streaming uploads requires measured joint rates, never assumed "
        "free bidirectional overlap)";
    return out;
  }
  out.ok = true;
  out.ms = state.makespan;
  out.noise_ms = state.noise_ms;
  out.has_estimates = state.has_estimates;
  out.all_proven = state.all_proven;
  out.ram_contention_mode = state.ram_mode;
  out.copy_slot_wait_ms = state.copy_slot_wait_ms;
  out.h2d_finish_ms = state.t_h2d;
  out.gpu_finish_ms = state.t_gpu;
  out.stage_time_bounds = std::move(state.stage_time_bounds);
  return out;
}

}  // namespace flyx::plan
