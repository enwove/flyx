// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 dependency-ordered pricing: LayerWork stages divided by SpeedTable rates
// and scheduled on hardware timelines, then ordered by whole-session time.
#include "core/plan/rank_candidates.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace flyx::plan {
namespace {

bool finite_positive(double v) { return std::isfinite(v) && v > 0; }

std::string order_name(interfaces::PassOrder o) { return o == interfaces::PassOrder::layer_by_layer ? "LBL" : "PBP"; }

std::string cold_name(interfaces::ColdPath c) {
  switch (c) {
    case interfaces::ColdPath::gpu_reads_ram:
      return "R";
    case interfaces::ColdPath::gpu_and_cpu:
      return "B";
    case interfaces::ColdPath::cpu:
      return "C";
  }
  return "?";
}

bool placement_equal(const Placement& a, const Placement& b) { return a == b; }

}  // namespace

std::string placement_key(const Placement& p) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/R%d/%s/%s/K%d/C%d/D%d/H%d/F%d", p.gpu_layers, p.gpu_experts_per_layer,
                p.rows_per_pass, order_name(p.order).c_str(), cold_name(p.cold_path).c_str(), p.gpu_kv_positions,
                p.cpu_attention_positions, p.device_positions, p.hosted_copies, p.kv_full_precision_rows);
  return buf;
}

std::string offload_candidate_name(const OffloadCandidate& p) { return p.candidate_id; }

CandidateQuote requote_decode_after_prefill(const CandidateQuote& old, PhaseQuote new_decode,
                                            std::optional<SwitchEdgeQuote> new_edge, uint64_t new_epoch,
                                            uint64_t new_quote_id) {
  CandidateQuote out = old;
  out.epoch = new_epoch;
  out.quote_id = new_quote_id;
  out.decode = std::move(new_decode);
  out.prefill_to_decode = std::move(new_edge);
  // The old (epoch, quote_id) quote is never mutated in place: this returns a
  // new quote; the caller keeps the old one untouched and re-checks gates.
  return out;
}

namespace {

// One priced stage: its duration plus how it was established.
struct StagePrice {
  bool ok = false;
  std::string fail;
  double ms = 0;
  bool has_estimates = false;
  bool measured = true;  // every input labeled measurement (no physics estimate)
};

const MeasuredStageSample* find_sample(const SpeedTable& speed, const interfaces::WorkStage& stage,
                                       const std::string& pkey, int ctx_lo, int ctx_hi, int rows, int layer_index) {
  for (const auto& s : speed.measured_stage_ms) {
    if (s.device != stage.device) continue;
    if (s.kernel != stage.kernel) continue;
    if (s.placement_key != pkey) continue;
    if (!(s.min_context_pos <= ctx_lo && ctx_hi <= s.max_context_pos)) continue;
    if (!(s.min_rows <= rows && rows <= s.max_rows)) continue;
    if (!s.timing_boundary.empty() && s.timing_boundary != stage.stage_id) continue;
    if (s.layer_index >= 0 && s.layer_index != layer_index) continue;
    if (!s.covered_stages.empty() &&
        std::find(s.covered_stages.begin(), s.covered_stages.end(), stage.stage_id) == s.covered_stages.end())
      continue;
    if (!finite_positive(s.ms)) continue;
    return &s;
  }
  return nullptr;
}

// Formula duration of one stage (no measurement). Fails where a required
// rate or fixed cost is unknown: the candidate is then an incomplete
// estimate, never ranked.
StagePrice price_stage_formula(const interfaces::WorkStage& stage, const SpeedTable& speed, int cpu_threads) {
  using Device = interfaces::WorkStage::Device;
  StagePrice out;
  out.ok = true;
  const double bytes = stage.bytes;
  const double flops = stage.flops;
  auto need_rate = [&](const TimedValue& t, const char* what) -> const TimedValue* {
    if (t.counted_by == TimeCountedBy::unknown || !finite_positive(t.value)) {
      out.ok = false;
      out.fail = std::string("incomplete estimate: ") + what + " unknown";
      return nullptr;
    }
    if (t.counted_by != TimeCountedBy::measurement) out.measured = false;
    if (t.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    return &t;
  };
  switch (stage.device) {
    case Device::gpu: {
      double t = 0;
      if (bytes > 0) {
        const TimedValue* r = need_rate(speed.vram_bytes_per_ms, "vram_bytes_per_ms");
        if (!r) return out;
        t = std::max(t, bytes / r->value);
      } else if (bytes < 0 || !std::isfinite(bytes)) {
        out.ok = false;
        out.fail = "incomplete estimate: gpu stage has non-finite bytes";
        return out;
      }
      if (flops > 0) {
        const TimedValue f = speed.gpu_flops(stage.precision);
        const TimedValue* r = need_rate(f, "gpu_flops_per_ms");
        if (!r) return out;
        t = std::max(t, flops / r->value);
      } else if (flops < 0 || !std::isfinite(flops)) {
        out.ok = false;
        out.fail = "incomplete estimate: gpu stage has non-finite flops";
        return out;
      }
      out.ms = t;
      break;
    }
    case Device::cpu: {
      if (!stage.cpu_items.empty()) {
        // One item per cold expert, scheduled across cpu_threads: CPU
        // compute ONLY (transfers and the merge are separate stages).
        const int threads = std::max(1, cpu_threads);
        double sum = 0, worst = 0;
        for (const auto& item : stage.cpu_items) {
          double item_ms = 0;
          if (item.bytes > 0) {
            const TimedValue* r = need_rate(speed.ram_bytes_per_ms, "ram_bytes_per_ms");
            if (!r) return out;
            item_ms = std::max(item_ms, item.bytes / r->value);
          }
          if (item.flops > 0) {
            const TimedValue f = speed.cpu_flops(item.precision, 1);
            const TimedValue* r = need_rate(f, "cpu_flops_per_ms");
            if (!r) return out;
            item_ms = std::max(item_ms, item.flops / r->value);
          }
          if (!(item.bytes >= 0) || !(item.flops >= 0)) {
            out.ok = false;
            out.fail = "incomplete estimate: cpu item has non-finite work";
            return out;
          }
          sum += item_ms;
          worst = std::max(worst, item_ms);
        }
        out.ms = std::max(worst, sum / double(threads));
      } else {
        double t = 0;
        if (bytes > 0) {
          const TimedValue* r = need_rate(speed.ram_bytes_per_ms, "ram_bytes_per_ms");
          if (!r) return out;
          t = std::max(t, bytes / r->value);
        }
        if (flops > 0) {
          const TimedValue f = speed.cpu_flops(stage.precision, 1);
          const TimedValue* r = need_rate(f, "cpu_flops_per_ms");
          if (!r) return out;
          t = std::max(t, flops / r->value);
        }
        out.ms = t;
      }
      break;
    }
    case Device::pcie_h2d:
    case Device::pcie_d2h: {
      if (bytes < 0 || !std::isfinite(bytes)) {
        out.ok = false;
        out.fail = "incomplete estimate: copy stage has non-finite bytes";
        return out;
      }
      if (bytes == 0) {
        out.ms = 0;
        break;
      }
      bool interp = false;
      const TimedValue r = speed.pcie_bytes_per_ms.at(stage.device == Device::pcie_h2d, stage.pinned_host, bytes,
                                                      &interp);
      if (r.counted_by == TimeCountedBy::unknown || !finite_positive(r.value)) {
        out.ok = false;
        out.fail = "incomplete estimate: pcie_bytes_per_ms unknown for this copy";
        return out;
      }
      if (r.counted_by != TimeCountedBy::measurement) out.measured = false;
      if (r.counted_by == TimeCountedBy::physics_estimate || interp) out.has_estimates = true;
      out.ms = bytes / r.value;
      if (stage.needs_copy_start) {
        const TimedValue* c = need_rate(speed.copy_start_ms, "copy_start_ms");
        if (!c) return out;
        out.ms += c->value;
      }
      break;
    }
    case Device::disk: {
      if (bytes < 0 || !std::isfinite(bytes)) {
        out.ok = false;
        out.fail = "incomplete estimate: disk stage has non-finite bytes";
        return out;
      }
      if (bytes == 0) {
        out.ms = 0;
        break;
      }
      const TimedValue* r = need_rate(speed.disk_read_bytes_per_ms, "disk_read_bytes_per_ms");
      if (!r) return out;
      out.ms = bytes / r->value;
      break;
    }
    case Device::host_ram_stage: {
      if (bytes < 0 || !std::isfinite(bytes)) {
        out.ok = false;
        out.fail = "incomplete estimate: host stage has non-finite bytes";
        return out;
      }
      if (bytes == 0) {
        out.ms = 0;
        break;
      }
      const TimedValue* r = need_rate(speed.ram_bytes_per_ms, "ram_bytes_per_ms");
      if (!r) return out;
      out.ms = bytes / r->value;
      break;
    }
  }
  if (stage.needs_sync) {
    if (speed.sync_ms.counted_by == TimeCountedBy::unknown || !std::isfinite(speed.sync_ms.value) ||
        speed.sync_ms.value < 0) {
      out.ok = false;
      out.fail = "incomplete estimate: sync_ms unknown";
      return out;
    }
    if (speed.sync_ms.counted_by != TimeCountedBy::measurement) out.measured = false;
    if (speed.sync_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.sync_ms.value;
  }
  if (!std::isfinite(out.ms) || out.ms < 0) {
    out.ok = false;
    out.fail = "incomplete estimate: stage price is non-finite";
    return out;
  }
  return out;
}

struct PhasePrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool all_measured = true;
};

// One schedulable item: a stage of one layer's chunk.
struct Item {
  int layer = 0;
  int chunk = 0;  // pass/chunk index; -1 for once-per-layer upload groups
  int stage_idx = 0;
  const interfaces::WorkStage* stage = nullptr;
  int ctx_lo = 0;
  int ctx_hi = 0;
  int chunk_rows = 0;
};

int64_t item_key(int layer, int chunk, int stage_idx) {
  return (int64_t(layer) << 32) | (int64_t(uint32_t(chunk + 1)) << 24) | int64_t(uint32_t(stage_idx));
}

bool is_upload_group_stage(const interfaces::WorkStage& s) {
  return s.stage_id == "weight_upload" || s.stage_id == "weight_disk" || s.stage_id == "weight_host_stage";
}

PhasePrice price_phase(const PhaseQuote& phase, const SpeedTable& speed, const std::string& candidate_id,
                       const std::string& scope, int prompt_rows, int context_pos, int cpu_threads,
                       std::vector<WiderIsSlower>* anomalies) {
  using Device = interfaces::WorkStage::Device;
  PhasePrice out;
  if (!phase.capacity_known) {
    out.reason = "unknown capacity: L2 quoted no fit for this phase";
    return out;
  }
  if (!phase.fits) {
    out.reason = "over budget: this phase does not fit";
    return out;
  }
  if (phase.layers.empty()) {
    out.reason = "no layer work quoted for this phase";
    return out;
  }
  const int width = phase.placement.rows_per_pass > 0 ? phase.placement.rows_per_pass : prompt_rows;
  if (prompt_rows <= 0) {
    out.ok = true;
    out.ms = 0;
    return out;
  }
  if (width <= 0) {
    out.reason = "no pass width: rows_per_pass is missing or not positive";
    return out;
  }
  const int chunks = (prompt_rows + width - 1) / width;
  const bool vertical = phase.placement.order == interfaces::PassOrder::layer_by_layer;
  const std::string pkey = placement_key(phase.placement);

  // Build the execution order: uploads once per layer for vertical
  // streaming, per pass otherwise; compute stages per chunk either way.
  std::vector<Item> items;
  for (size_t l = 0; l < phase.layers.size(); ++l) {
    const auto& lw = phase.layers[l];
    if (vertical) {
      for (size_t s = 0; s < lw.stages.size(); ++s) {
        const auto& st = lw.stages[s];
        if (is_upload_group_stage(st)) {
          items.push_back({int(l), -1, int(s), &st, context_pos, context_pos, 0});
        }
      }
      for (int k = 0; k < chunks; ++k) {
        const int c0 = k * width;
        const int c1 = std::min(prompt_rows, c0 + width);
        for (size_t s = 0; s < lw.stages.size(); ++s) {
          const auto& st = lw.stages[s];
          if (is_upload_group_stage(st)) continue;
          items.push_back({int(l), k, int(s), &st, context_pos + c0, context_pos + c1, c1 - c0});
        }
      }
    } else {
      for (int k = 0; k < chunks; ++k) {
        const int c0 = k * width;
        const int c1 = std::min(prompt_rows, c0 + width);
        for (size_t s = 0; s < lw.stages.size(); ++s) {
          items.push_back({int(l), k, int(s), &lw.stages[s], context_pos + c0, context_pos + c1, c1 - c0});
        }
      }
    }
  }

  // Whole-layer samples first: a sample declaring several of one layer's
  // stages replaces them ONCE collectively (never double-counted).
  struct Consumed {
    int64_t key = 0;
  };
  std::vector<int64_t> consumed;
  std::vector<double> whole_ms_by_layer(phase.layers.size(), -1.0);
  std::vector<char> whole_used(phase.layers.size(), 0);
  for (size_t l = 0; l < phase.layers.size(); ++l) {
    const auto& lw = phase.layers[l];
    for (const auto& s : speed.measured_stage_ms) {
      if (s.covered_stages.size() < 2) continue;
      if (s.layer_index >= 0 && s.layer_index != int(l)) continue;
      if (s.placement_key != pkey) continue;
      if (!s.timing_boundary.empty()) continue;  // whole-layer samples carry no single-stage boundary
      if (!(s.min_context_pos <= context_pos && context_pos + prompt_rows <= s.max_context_pos)) continue;
      if (!(s.min_rows <= width && width <= s.max_rows)) continue;
      if (!finite_positive(s.ms)) continue;
      // Covered stages must all belong to this layer.
      bool all_here = true;
      for (const auto& c : s.covered_stages) {
        bool found = false;
        for (const auto& st : lw.stages) {
          if (st.stage_id == c) {
            found = true;
            break;
          }
        }
        if (!found) {
          all_here = false;
          break;
        }
      }
      if (!all_here) continue;  // spans layers: cross-check only, never split per layer
      if (whole_used[l]) continue;
      whole_used[size_t(l)] = 1;
      whole_ms_by_layer[l] = s.ms;
      for (const auto& c : s.covered_stages) {
        for (size_t si = 0; si < lw.stages.size(); ++si) {
          if (lw.stages[si].stage_id != c) continue;
          // Consumed in every chunk group of this layer.
          if (vertical) {
            consumed.push_back(item_key(int(l), -1, int(si)));
            for (int k = 0; k < chunks; ++k) consumed.push_back(item_key(int(l), k, int(si)));
          } else {
            for (int k = 0; k < chunks; ++k) consumed.push_back(item_key(int(l), k, int(si)));
          }
        }
      }
      // Formula-vs-measurement gap on the whole layer: rank with the
      // measurement, record the gap to locate the slow step.
      double formula_sum = 0;
      bool formula_ok = true;
      for (const auto& c : s.covered_stages) {
        for (const auto& st : lw.stages) {
          if (st.stage_id != c) continue;
          StagePrice f = price_stage_formula(st, speed, cpu_threads);
          if (!f.ok) {
            formula_ok = false;
            break;
          }
          // Diagnostic only: the ranking uses the measurement, so the
          // formula's inputs never taint has_estimates here.
          formula_sum += f.ms * double(vertical ? chunks : 1);
        }
      }
      if (formula_ok && s.ms > 0 && std::fabs(formula_sum - s.ms) / s.ms > 0.25) {
        if (anomalies) {
          WiderIsSlower a;
          a.scope = scope;
          a.candidate_id = candidate_id;
          a.pass_pos = context_pos;
          a.narrower_rows = width;
          a.wider_rows = width;
          a.narrower_ms_per_row = formula_sum / double(std::max(1, prompt_rows));
          a.wider_ms_per_row = s.ms / double(std::max(1, prompt_rows));
          a.stage_id = "layer:" + std::to_string(l);
          a.formula_ms = formula_sum;
          a.measured_ms = s.ms;
          a.is_formula_gap = true;
          anomalies->push_back(a);
        }
      }
      break;  // one whole-layer sample per layer
    }
  }
  auto is_consumed = [&](int64_t k) {
    return std::find(consumed.begin(), consumed.end(), k) != consumed.end();
  };

  // Timelines: GPU compute, same-direction copy queues (H2D/D2H serialize),
  // disk, and host RAM. CPU compute, PCIe copies, and host staging share one
  // host-RAM timeline while the concurrent rate is unknown.
  const bool ram_shared =
      speed.concurrent_ram_bytes_per_ms.counted_by == TimeCountedBy::unknown;
  double t_gpu = 0, t_h2d = 0, t_d2h = 0, t_disk = 0, t_host = 0, t_cpu = 0, t_ram = 0;
  std::vector<double> slot_free(size_t(std::max(1, phase.buffer_count)), 0.0);
  // GPU completion per (layer, chunk) for waits_for_prev_layer_gpu chaining.
  std::vector<std::pair<int64_t, double>> layer_chunk_gpu;
  auto layer_chunk_end = [&](int layer, int chunk) -> double {
    const int64_t k = (int64_t(layer) << 32) | int64_t(uint32_t(chunk + 1));
    for (const auto& [key, t] : layer_chunk_gpu) {
      if (key == k) return t;
    }
    return 0.0;
  };
  auto layer_chunk_set = [&](int layer, int chunk, double t) {
    const int64_t k = (int64_t(layer) << 32) | int64_t(uint32_t(chunk + 1));
    for (auto& [key, v] : layer_chunk_gpu) {
      if (key == k) {
        v = std::max(v, t);
        return;
      }
    }
    layer_chunk_gpu.push_back({k, t});
  };
  // Stage end times by item key, for depends_on edges.
  std::vector<std::pair<int64_t, double>> ends;
  ends.reserve(items.size());
  auto end_of = [&](int64_t k) -> double {
    for (const auto& [key, t] : ends) {
      if (key == k) return t;
    }
    return 0.0;
  };
  auto set_end = [&](int64_t k, double t) {
    for (auto& [key, v] : ends) {
      if (key == k) {
        v = std::max(v, t);
        return;
      }
    }
    ends.push_back({k, t});
  };

  auto resource_now = [&](Device d) -> double {
    if (ram_shared && (d == Device::cpu || d == Device::pcie_h2d || d == Device::pcie_d2h ||
                       d == Device::host_ram_stage))
      return t_ram;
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
  };
  auto resource_advance = [&](Device d, double t) {
    if (ram_shared && (d == Device::cpu || d == Device::pcie_h2d || d == Device::pcie_d2h ||
                       d == Device::host_ram_stage)) {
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
  };

  for (const auto& it : items) {
    const int64_t key = item_key(it.layer, it.chunk, it.stage_idx);
    const auto& st = *it.stage;
    if (is_consumed(key)) {
      set_end(key, end_of(key));  // priced once via the whole-layer sample
      continue;
    }
    // Measured single-stage match first; the formula still runs beside it
    // so a large gap is recorded while the ranking uses the measurement.
    const MeasuredStageSample* sample =
        (it.chunk_rows > 0 || it.chunk == -1)
            ? find_sample(speed, st, pkey, it.ctx_lo, it.ctx_hi == it.ctx_lo ? it.ctx_lo + 1 : it.ctx_hi,
                          it.chunk_rows > 0 ? it.chunk_rows : width, it.layer)
            : nullptr;
    StagePrice formula = price_stage_formula(st, speed, cpu_threads);
    if (!formula.ok) {
      out.reason = formula.fail + " (stage " + st.stage_id + ", layer " + std::to_string(it.layer) + ")";
      return out;
    }
    double dur = formula.ms;
    bool used_measured = false;
    if (sample) {
      if (std::fabs(formula.ms - sample->ms) / std::max(1e-9, sample->ms) > 0.25) {
        if (anomalies) {
          WiderIsSlower a;
          a.scope = scope;
          a.candidate_id = candidate_id;
          a.pass_pos = it.ctx_lo;
          a.narrower_rows = it.chunk_rows > 0 ? it.chunk_rows : width;
          a.wider_rows = a.narrower_rows;
          a.narrower_ms_per_row = formula.ms / double(std::max(1, a.narrower_rows));
          a.wider_ms_per_row = sample->ms / double(std::max(1, a.narrower_rows));
          a.stage_id = st.stage_id;
          a.formula_ms = formula.ms;
          a.measured_ms = sample->ms;
          a.is_formula_gap = true;
          anomalies->push_back(a);
        }
      }
      dur = sample->ms;
      used_measured = true;
    } else if (!used_measured) {
      if (formula.has_estimates) out.has_estimates = true;
      if (!formula.measured) out.all_measured = false;
    }

    double start = resource_now(st.device);
    // Dependency-ordered: every depends_on edge first.
    for (int dep : st.depends_on) {
      start = std::max(start, end_of(item_key(it.layer, it.chunk, dep)));
    }
    // Weight streaming: uploads wait for a free buffer slot. Layer 0's
    // upload and GPU compute never overlap: compute depends on the upload.
    if (st.waits_for_weight_buffer) {
      double earliest = std::numeric_limits<double>::infinity();
      size_t slot = 0;
      for (size_t i = 0; i < slot_free.size(); ++i) {
        if (slot_free[i] < earliest) {
          earliest = slot_free[i];
          slot = i;
        }
      }
      start = std::max(start, earliest);
      const double end = start + dur;
      slot_free[slot] = end;  // held until this layer's GPU use releases it
      resource_advance(st.device, end);
      set_end(key, end);
      continue;
    }
    if (st.waits_for_prev_layer_gpu && it.layer > 0) {
      // Chains to the previous layer's GPU completion in the same chunk:
      // the next layer's front waits for this layer's compute, while the
      // next layer's weight upload prefetches beside it where a slot is free.
      start = std::max(start, layer_chunk_end(it.layer - 1, it.chunk));
    }
    const double end = start + dur;
    resource_advance(st.device, end);
    if (st.device == Device::gpu) {
      layer_chunk_set(it.layer, it.chunk, end);
    }
    if (st.releases_weight_buffer) {
      for (auto& s : slot_free) s = std::min(s, end);
    }
    set_end(key, end);
  }

  double finish = 0;
  for (const auto& [key, t] : ends) finish = std::max(finish, t);
  // Whole-layer samples counted ONCE per layer on top of the scheduled rest.
  for (size_t l = 0; l < phase.layers.size(); ++l) {
    if (whole_used[l]) {
      // The sample replaces its covered stages collectively: schedule it
      // after the layer's other GPU work.
      double layer_max = 0;
      for (int k = -1; k < chunks; ++k) layer_max = std::max(layer_max, layer_chunk_end(int(l), k));
      const double start = std::max(t_gpu, layer_max);
      const double end = start + whole_ms_by_layer[l];
      t_gpu = end;
      layer_chunk_set(int(l), chunks - 1, end);
      finish = std::max(finish, end);
    }
  }
  out.ok = true;
  out.ms = finish;
  return out;
}

struct SwitchPrice {
  bool ok = false;
  std::string reason;
  double ms = 0;
  bool has_estimates = false;
  bool all_measured = true;
};

SwitchPrice price_switch(const SwitchEdgeQuote& e, const SpeedTable& speed) {
  SwitchPrice out;
  if (!e.feasible) {
    out.reason = "switch not feasible: L2 proved no legal move";
    return out;
  }
  if (!e.capacity_known) {
    out.reason = "unknown capacity: the switch peak was never quoted";
    return out;
  }
  const struct Dir {
    uint64_t bytes;
    bool h2d;
    const char* what;
  } dirs[] = {{e.download_bytes, false, "download"}, {e.upload_bytes, true, "upload"}};
  for (const auto& d : dirs) {
    if (d.bytes == 0) continue;
    bool interp = false;
    const TimedValue r = speed.pcie_bytes_per_ms.at(d.h2d, true, double(d.bytes), &interp);
    if (r.counted_by == TimeCountedBy::unknown || !finite_positive(r.value)) {
      out.reason = std::string("incomplete estimate: pcie_bytes_per_ms unknown for the switch ") + d.what;
      return out;
    }
    if (r.counted_by == TimeCountedBy::physics_estimate || interp) out.has_estimates = true;
    out.ms += double(d.bytes) / r.value;
    if (speed.copy_start_ms.counted_by == TimeCountedBy::unknown || !std::isfinite(speed.copy_start_ms.value) ||
        speed.copy_start_ms.value < 0) {
      out.reason = "incomplete estimate: copy_start_ms unknown";
      return out;
    }
    if (speed.copy_start_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.copy_start_ms.value;
  }
  if (e.needs_drain || e.needs_rebuild) {
    if (speed.sync_ms.counted_by == TimeCountedBy::unknown) {
      out.reason = "incomplete estimate: sync_ms unknown";
      return out;
    }
    if (speed.sync_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.sync_ms.value;
  }
  if (e.needs_graph_capture) {
    if (speed.graph_capture_ms.counted_by == TimeCountedBy::unknown) {
      out.reason = "incomplete estimate: graph_capture_ms unknown";
      return out;
    }
    if (speed.graph_capture_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.graph_capture_ms.value;
  }
  if (!std::isfinite(out.ms) || out.ms < 0) {
    out.reason = "incomplete estimate: switch price is non-finite";
    return out;
  }
  out.ok = true;
  return out;
}

}  // namespace

SwitchEval evaluate_switch(double stay_ms, double switch_plan_ms, double switch_ms, double incremental_return_ms,
                            double estimate_error_ms) {
  SwitchEval out;
  out.stay_ms = stay_ms;
  out.switch_plan_ms = switch_plan_ms;
  out.switch_ms = switch_ms;
  out.incremental_return_ms = incremental_return_ms;
  out.estimate_error_ms = estimate_error_ms;
  // The return cost already inside switch_ms is never deducted twice:
  // incremental_return_ms carries only the extra, non-double-counted part.
  out.conservative_net_saving = (stay_ms - switch_plan_ms) - switch_ms - incremental_return_ms - estimate_error_ms;
  out.should_switch = out.conservative_net_saving > 0;
  return out;
}

std::vector<OffloadCandidate> rank_candidates(const RankInputs& in, std::vector<RejectedCandidate>* refused,
                                              std::vector<WiderIsSlower>* anomalies) {
  auto refuse = [&](const std::string& id, const std::string& reason) {
    if (refused) refused->push_back({id, reason});
  };
  if (in.candidates.empty()) {
    refuse("", "no candidates to rank");
    return {};
  }
  if (in.workload.prompt_rows < 0 || in.workload.remaining_decode < 0) {
    refuse("", "negative prompt_rows or remaining_decode");
    return {};
  }
  if (in.workload.remaining_decode > 0) {
    if (!(in.workload.tokens_per_round > 0) || !std::isfinite(in.workload.tokens_per_round)) {
      refuse("", "no decode geometry quote: tokens_per_round must be positive where decode runs");
      return {};
    }
    if (in.workload.decode_rows < 1) {
      refuse("", "no decode geometry quote: decode_rows must be positive where decode runs");
      return {};
    }
  }
  if (in.cpu_threads < 1) {
    refuse("", "no CPU pool: cpu_threads is missing or not positive");
    return {};
  }

  std::vector<OffloadCandidate> priced;
  for (const CandidateQuote& q : in.candidates) {
    const std::string& id = q.candidate_id.empty() ? std::string("<unnamed>") : q.candidate_id;
    if (q.candidate_id.empty()) {
      refuse(id, "missing candidate_id");
      continue;
    }
    const bool decode_runs = in.workload.remaining_decode > 0;
    // Edge presence: a switch edge is quoted whenever the placements differ.
    if (in.has_current && !placement_equal(in.current_placement, q.prefill.placement) && !q.current_to_prefill) {
      refuse(id, "no transition quote: current_to_prefill is missing for a changed prefill placement");
      continue;
    }
    if (!placement_equal(q.prefill.placement, q.decode.placement) && decode_runs && !q.prefill_to_decode) {
      refuse(id, "no transition quote: prefill_to_decode is missing for a changed decode placement");
      continue;
    }

    bool has_estimates = (q.bytes_counted_by == BytesCountedBy::estimate);
    bool all_measured = (q.bytes_counted_by == BytesCountedBy::measurement);
    double switch_ms = 0;
    if (q.current_to_prefill) {
      SwitchPrice s = price_switch(*q.current_to_prefill, in.speed);
      if (!s.ok) {
        refuse(id, s.reason);
        continue;
      }
      switch_ms += s.ms;
      has_estimates = has_estimates || s.has_estimates;
      all_measured = all_measured && s.all_measured;
    }
    PhasePrice pre;
    pre.ok = true;
    if (in.workload.prompt_rows > 0) {
      pre = price_phase(q.prefill, in.speed, q.candidate_id, "prefill", in.workload.prompt_rows,
                        in.workload.reused_prefix, in.cpu_threads, anomalies);
      if (!pre.ok) {
        refuse(id, pre.reason);
        continue;
      }
      has_estimates = has_estimates || pre.has_estimates;
      all_measured = all_measured && pre.all_measured;
    }
    SwitchPrice s2;
    s2.ok = true;
    if (q.prefill_to_decode) {
      s2 = price_switch(*q.prefill_to_decode, in.speed);
      if (!s2.ok) {
        refuse(id, s2.reason);
        continue;
      }
      switch_ms += s2.ms;
      has_estimates = has_estimates || s2.has_estimates;
      all_measured = all_measured && s2.all_measured;
    }
    double decode_total = 0, ms_per_token = 0;
    if (decode_runs) {
      PhasePrice dec = price_phase(q.decode, in.speed, q.candidate_id, "decode", in.workload.decode_rows,
                                   in.workload.reused_prefix + in.workload.prompt_rows, in.cpu_threads, anomalies);
      if (!dec.ok) {
        refuse(id, dec.reason);
        continue;
      }
      has_estimates = has_estimates || dec.has_estimates;
      all_measured = all_measured && dec.all_measured;
      ms_per_token = dec.ms / in.workload.tokens_per_round;
      if (!std::isfinite(ms_per_token) || ms_per_token < 0) {
        refuse(id, "decode round price is non-finite");
        continue;
      }
      decode_total = ms_per_token * double(in.workload.remaining_decode);
    }
    const double prefill_ms = pre.ok ? pre.ms : 0;
    const double ttft_ms = switch_ms + prefill_ms + (q.prefill_to_decode ? s2.ms : 0);
    const double whole = prefill_ms + switch_ms + decode_total;

    // Execution authorization gates: the decode floor and the two relative
    // bars against the same chat baseline. Estimates are ranked (labeled)
    // but never authorized: authorization needs measurement or a provable
    // conservative bound.
    if (decode_runs && in.gates.min_tokens_per_second > 0) {
      if (!std::isfinite(in.gates.min_tokens_per_second) || in.gates.min_tokens_per_second < 0) {
        refuse(id, "invalid gate: min_tokens_per_second is non-finite");
        continue;
      }
      const double tok_s = ms_per_token > 0 ? 1000.0 / ms_per_token : std::numeric_limits<double>::infinity();
      if (!(tok_s >= in.gates.min_tokens_per_second)) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "below the decode floor: %.1f tok/s under %.1f min_tokens_per_second", tok_s,
                      in.gates.min_tokens_per_second);
        refuse(id, buf);
        continue;
      }
    }
    if (decode_runs && in.gates.chat_decode_ms_per_token > 0) {
      if (ms_per_token > in.gates.chat_decode_ms_per_token * 1.01) {
        char buf[192];
        std::snprintf(buf, sizeof(buf),
                      "chat decode more than 1%% slower: %.4f ms/token over baseline %.4f", ms_per_token,
                      in.gates.chat_decode_ms_per_token);
        refuse(id, buf);
        continue;
      }
    }
    if (in.gates.chat_ttft_ms > 0 && (in.workload.prompt_rows > 0)) {
      if (ttft_ms > in.gates.chat_ttft_ms * 1.05) {
        char buf[192];
        std::snprintf(buf, sizeof(buf), "chat TTFT more than 5%% slower: %.3f ms over baseline %.3f", ttft_ms,
                      in.gates.chat_ttft_ms);
        refuse(id, buf);
        continue;
      }
    }

    OffloadCandidate c;
    c.candidate_id = q.candidate_id;
    c.quote_epoch = q.epoch;
    c.quote_id = q.quote_id;
    c.gpu_layers = q.prefill.placement.gpu_layers;
    c.gpu_experts_per_layer = q.prefill.placement.gpu_experts_per_layer;
    c.rows_per_pass = q.prefill.placement.rows_per_pass;
    c.whole_ms = whole;
    c.prefill_ms = prefill_ms;
    c.decode_ms = decode_total;
    c.switch_ms = switch_ms;
    c.ttft_ms = ttft_ms;
    c.ms_per_token = ms_per_token;
    c.has_estimates = has_estimates;
    c.authorized_for_execution = !has_estimates && all_measured;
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

BestCandidateTable build_best_candidate_table(const std::vector<OffloadCandidate>& ranked, const RankInputs& in,
                                              int bucket_rows, int max_prompt_rows) {
  BestCandidateTable t;
  t.speed_table_version = in.speed.version;
  t.has_current = in.has_current;
  t.current_placement = in.current_placement;
  t.workload = in.workload;
  t.gates = in.gates;
  t.bucket_rows = std::max(1, bucket_rows);
  // The quote epoch binds every executed edge: one table per epoch.
  uint64_t epoch = 0;
  if (!ranked.empty()) epoch = ranked.front().quote_epoch;
  t.quote_epoch = epoch;
  const int n_buckets = (std::max(1, max_prompt_rows) + t.bucket_rows - 1) / t.bucket_rows;
  t.buckets.reserve(size_t(n_buckets));
  for (int b = 0; b < n_buckets; ++b) {
    BestCandidateTable::Bucket bucket;
    bucket.prompt_lo = b * t.bucket_rows;
    bucket.prompt_hi = (b + 1) * t.bucket_rows;
    t.buckets.push_back(std::move(bucket));
  }
  const double build_rows = double(std::max(1, in.workload.prompt_rows));
  // Bounded short list per bucket: the top-4 by build whole_ms. Rankings that
  // cross inside a bucket are evaluated inline at lookup from each entry's
  // fixed/per-row cost model.
  std::vector<const OffloadCandidate*> order;
  order.reserve(ranked.size());
  for (const auto& c : ranked) {
    if (c.whole_ms) order.push_back(&c);
  }
  std::stable_sort(order.begin(), order.end(), [](const OffloadCandidate* a, const OffloadCandidate* b) {
    return *a->whole_ms < *b->whole_ms;
  });
  for (const auto* c : order) {
    BestCandidateTable::Entry e;
    e.candidate_id = c->candidate_id;
    e.quote_epoch = c->quote_epoch;
    e.quote_id = c->quote_id;
    e.rows_per_pass = c->rows_per_pass;
    e.fixed_ms = c->switch_ms + c->decode_ms;
    e.per_row_ms = (c->prefill_ms ? *c->prefill_ms : 0.0) / build_rows;
    e.has_estimates = c->has_estimates;
    e.authorized_for_execution = c->authorized_for_execution;
    for (auto& bucket : t.buckets) {
      if (bucket.entries.size() >= 4) continue;
      bucket.entries.push_back(e);
    }
    bool full = true;
    for (const auto& bucket : t.buckets) {
      if (bucket.entries.size() < 4) {
        full = false;
        break;
      }
    }
    if (full) break;
  }
  t.valid = !t.buckets.empty();
  return t;
}

PickResult pick_candidate(const BestCandidateTable& table, const PickQuery& q) noexcept {
  PickResult out;
  out.steps_taken = 1;
  if (!table.valid) {
    out.reason = "empty table";
    return out;
  }
  // The full key: version, epoch, placement, workload remainder, and ALL
  // THREE gates. A lower floor never serves a higher one.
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
  if (q.has_current != table.has_current) {
    out.reason = "current placement changed";
    return out;
  }
  out.steps_taken++;
  if (q.has_current && !(q.current_placement == table.current_placement)) {
    out.reason = "current placement changed";
    return out;
  }
  out.steps_taken++;
  if (!(q.workload.reused_prefix == table.workload.reused_prefix &&
        q.workload.remaining_decode == table.workload.remaining_decode &&
        q.workload.decode_rows == table.workload.decode_rows &&
        q.workload.tokens_per_round == table.workload.tokens_per_round)) {
    out.reason = "workload changed";
    return out;
  }
  out.steps_taken++;
  if (!(q.gates == table.gates)) {
    out.reason = "gates changed";
    return out;
  }
  out.steps_taken++;
  if (table.buckets.empty() || q.workload.prompt_rows < 0) {
    out.reason = "no bucket for this workload";
    return out;
  }
  size_t b = size_t(q.workload.prompt_rows / table.bucket_rows);
  if (b >= table.buckets.size()) b = table.buckets.size() - 1;
  const auto& bucket = table.buckets[b];
  out.steps_taken++;
  if (bucket.entries.empty()) {
    out.reason = "no bucket for this workload";
    return out;
  }
  // Inline evaluation of the bounded short list: no full scan, no heap.
  int best = -1;
  double best_cost = 0;
  for (size_t i = 0; i < bucket.entries.size(); ++i) {
    const auto& e = bucket.entries[i];
    const double cost = e.fixed_ms + e.per_row_ms * double(q.workload.prompt_rows);
    out.steps_taken++;
    if (out.steps_taken > kPickMaxSteps) {
      out.reason = "lookup step bound exceeded";
      out.bucket = -1;
      out.entry = -1;
      return out;
    }
    if (best < 0 || cost < best_cost) {
      best = int(i);
      best_cost = cost;
    }
  }
  out.valid = true;
  out.reason = "";
  out.bucket = int(b);
  out.entry = best;
  out.quote_epoch = bucket.entries[size_t(best)].quote_epoch;
  out.quote_id = bucket.entries[size_t(best)].quote_id;
  return out;
}

const BestCandidateTable::Entry* pick_entry(const BestCandidateTable& table, const PickResult& r) noexcept {
  if (!r.valid || r.bucket < 0 || r.entry < 0) return nullptr;
  if (size_t(r.bucket) >= table.buckets.size()) return nullptr;
  const auto& bucket = table.buckets[size_t(r.bucket)];
  if (size_t(r.entry) >= bucket.entries.size()) return nullptr;
  return &bucket.entries[size_t(r.entry)];
}

}  // namespace flyx::plan
