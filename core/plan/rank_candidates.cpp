// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L3 dependency-ordered pricing: LayerWork stages divided by SpeedTable rates
// and scheduled on hardware timelines, then ordered by whole-session time.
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

RankCandidateQuote requote_decode_after_prefill(const RankCandidateQuote& old, PhaseQuote new_decode,
                                                std::optional<SwitchEdgeQuote> new_edge, uint64_t new_epoch,
                                                std::string new_quote_id) {
  RankCandidateQuote out = old;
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
    // Single-stage match only: the sample must declare exactly this stage.
    // Multi-stage or multi-layer samples never match a single stage.
    if (s.covered_stages.size() != 1 || s.covered_stages[0] != stage.stage_id) continue;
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
          // Whole-stage CPU work (e.g. attn_cpu) scales with the pool.
          const TimedValue f = speed.cpu_flops(stage.precision, std::max(1, cpu_threads));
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

// Overflow-free item key: layer, chunk (upload groups are -1), stage index.
struct ItemKey {
  int layer = 0;
  int chunk = 0;
  int stage_idx = 0;
  bool operator==(const ItemKey&) const = default;
};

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

  // Build the execution order. pass_by_pass runs pass 0 over all layers
  // 0..L-1, then pass 1 over all layers, and so on. Vertical streaming
  // uploads once per layer, then runs all K chunks per layer.
  std::vector<Item> items;
  if (vertical) {
    for (size_t l = 0; l < phase.layers.size(); ++l) {
      const auto& lw = phase.layers[l];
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
    }
  } else {
    for (int k = 0; k < chunks; ++k) {
      const int c0 = k * width;
      const int c1 = std::min(prompt_rows, c0 + width);
      for (size_t l = 0; l < phase.layers.size(); ++l) {
        for (size_t s = 0; s < phase.layers[l].stages.size(); ++s) {
          items.push_back({int(l), k, int(s), &phase.layers[l].stages[s], context_pos + c0, context_pos + c1,
                           c1 - c0});
        }
      }
    }
  }

  // Whole-layer samples: matched PER (layer, chunk) against [ctx_lo, ctx_hi]
  // and chunk_rows, and scheduled IN PLACE in DAG order below. Every covered
  // stage must exist in that single layer; samples spanning stages outside
  // one layer only cross-check the priced pass, never replace a stage.
  struct WholeMatch {
    int layer = 0;
    int chunk = 0;
    const MeasuredStageSample* sample = nullptr;
    std::vector<int> covered;  // stage indices in this layer
    bool scheduled = false;
  };
  std::vector<WholeMatch> whole;
  for (size_t l = 0; l < phase.layers.size(); ++l) {
    const auto& lw = phase.layers[l];
    for (int k = 0; k < chunks; ++k) {
      const int c0 = k * width;
      const int c1 = std::min(prompt_rows, c0 + width);
      for (const auto& s : speed.measured_stage_ms) {
        if (s.covered_stages.size() < 2) continue;
        if (s.layer_index >= 0 && s.layer_index != int(l)) continue;
        if (s.placement_key != pkey) continue;
        if (!s.timing_boundary.empty()) continue;  // whole-layer samples carry no single-stage boundary
        if (!(s.min_context_pos <= context_pos + c0 && context_pos + c1 <= s.max_context_pos)) continue;
        if (!(s.min_rows <= (c1 - c0) && (c1 - c0) <= s.max_rows)) continue;
        if (!finite_positive(s.ms)) continue;
        std::vector<int> covered;
        bool all_here = true;
        for (const auto& c : s.covered_stages) {
          int si = -1;
          for (size_t i = 0; i < lw.stages.size(); ++i) {
            if (lw.stages[i].stage_id == c) {
              si = int(i);
              break;
            }
          }
          // Upload-group stages stream once per layer, never per chunk.
          if (si < 0 || is_upload_group_stage(lw.stages[size_t(si)])) {
            all_here = false;
            break;
          }
          covered.push_back(si);
        }
        if (!all_here) continue;  // spans layers: cross-check only, never split per layer
        whole.push_back({int(l), k, &s, std::move(covered), false});
        break;  // one whole-layer sample per (layer, chunk)
      }
    }
  }
  // Multi-layer whole-pass samples: never replace a stage; they only
  // cross-check the priced pass below.
  std::vector<const MeasuredStageSample*> cross_checks;
  for (const auto& s : speed.measured_stage_ms) {
    if (s.covered_stages.size() < 2 || !s.timing_boundary.empty()) continue;
    if (s.placement_key != pkey || !finite_positive(s.ms)) continue;
    if (!(s.min_context_pos <= context_pos && context_pos + prompt_rows <= s.max_context_pos)) continue;
    if (!(s.min_rows <= width && width <= s.max_rows)) continue;
    bool used = false;
    for (const auto& m : whole) {
      if (m.sample == &s) {
        used = true;
        break;
      }
    }
    if (!used) cross_checks.push_back(&s);
  }
  auto whole_for = [&](int layer, int chunk) -> WholeMatch* {
    for (auto& m : whole) {
      if (m.layer == layer && m.chunk == chunk) return &m;
    }
    return nullptr;
  };

  // Timelines: GPU compute, same-direction copy queues (H2D/D2H serialize),
  // disk, and host RAM. CPU compute, PCIe copies, and host staging share one
  // host-RAM timeline while the concurrent rate is unknown.
  const bool ram_shared =
      speed.concurrent_ram_bytes_per_ms.counted_by == TimeCountedBy::unknown;
  double t_gpu = 0, t_h2d = 0, t_d2h = 0, t_disk = 0, t_host = 0, t_cpu = 0, t_ram = 0;
  std::vector<double> slot_free(size_t(std::max(1, phase.buffer_count)), 0.0);
  // Exact buffer slot held per (layer, upload chunk): upload_chunk is -1 in
  // vertical mode (one upload group per layer), else the pass index.
  std::vector<std::tuple<int, int, int>> held;  // (layer, upload_chunk, slot)
  auto held_find = [&](int layer, int uchunk) -> int {
    for (const auto& [l, u, s] : held) {
      if (l == layer && u == uchunk) return s;
    }
    return -1;
  };
  auto held_set = [&](int layer, int uchunk, int slot) {
    for (auto& [l, u, s] : held) {
      if (l == layer && u == uchunk) {
        s = slot;
        return;
      }
    }
    held.push_back({layer, uchunk, slot});
  };
  // GPU completion per (layer, chunk) for waits_for_prev_layer_gpu chaining.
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
  // Stage end times by item key, for depends_on edges.
  std::vector<std::pair<ItemKey, double>> ends;
  ends.reserve(items.size());
  auto end_of = [&](ItemKey k) -> double {
    for (const auto& [key, t] : ends) {
      if (key == k) return t;
    }
    return 0.0;
  };
  auto set_end = [&](ItemKey k, double t) {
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

  // Upload-group stage index lookup for dependency edges.
  auto is_upload_dep = [&](int layer, int dep) {
    return dep >= 0 && size_t(dep) < phase.layers[size_t(layer)].stages.size() &&
           is_upload_group_stage(phase.layers[size_t(layer)].stages[size_t(dep)]);
  };

  for (const auto& it : items) {
    const ItemKey key{it.layer, it.chunk, it.stage_idx};
    const auto& st = *it.stage;
    // Whole-layer sample scheduled IN PLACE in DAG order: when its first
    // covered stage is reached, every covered stage takes the sample's end,
    // so downstream stages (here and in layer + 1) see it, never t = 0.
    if (WholeMatch* wm = whole_for(it.layer, it.chunk)) {
      const bool in_whole =
          std::find(wm->covered.begin(), wm->covered.end(), it.stage_idx) != wm->covered.end();
      if (in_whole) {
        if (wm->scheduled) continue;  // counted once; the end below stands for the whole set
        wm->scheduled = true;
        const MeasuredStageSample* sample = wm->sample;
        double start = resource_now(sample->device);
        bool need_prev_gpu = false;
        bool need_buf = false;
        bool release_buf = false;
        for (int si : wm->covered) {
          const auto& cst = phase.layers[size_t(it.layer)].stages[size_t(si)];
          for (int dep : cst.depends_on) {
            if (std::find(wm->covered.begin(), wm->covered.end(), dep) != wm->covered.end()) continue;
            const int dep_chunk = (vertical && is_upload_dep(it.layer, dep)) ? -1 : it.chunk;
            start = std::max(start, end_of({it.layer, dep_chunk, dep}));
          }
          if (cst.waits_for_prev_layer_gpu && it.layer > 0) need_prev_gpu = true;
          if (cst.waits_for_weight_buffer) need_buf = true;
          if (cst.releases_weight_buffer && (!vertical || it.chunk == chunks - 1)) release_buf = true;
        }
        if (need_prev_gpu) start = std::max(start, layer_chunk_end(it.layer - 1, it.chunk));
        const int uchunk = vertical ? -1 : it.chunk;
        if (need_buf) {
          size_t slot = 0;
          for (size_t i = 1; i < slot_free.size(); ++i) {
            if (slot_free[i] < slot_free[slot]) slot = i;
          }
          start = std::max(start, slot_free[slot]);
          held_set(it.layer, uchunk, int(slot));
          slot_free[slot] = start + sample->ms;
        }
        const double end = start + sample->ms;
        resource_advance(sample->device, end);
        if (sample->device == Device::gpu) layer_chunk_set(it.layer, it.chunk, end);
        if (release_buf) {
          const int h = held_find(it.layer, uchunk);
          if (h >= 0) slot_free[size_t(h)] = std::max(slot_free[size_t(h)], end);
        }
        for (int si : wm->covered) set_end({it.layer, it.chunk, si}, end);
        // Formula-vs-measurement gap on the covered set: rank with the
        // measurement, record the gap to locate the slow step. Diagnostic
        // only: the formula's inputs never taint has_estimates here.
        {
          double formula_sum = 0;
          bool formula_ok = true;
          for (int si : wm->covered) {
            StagePrice f = price_stage_formula(phase.layers[size_t(it.layer)].stages[size_t(si)], speed,
                                               cpu_threads);
            if (!f.ok) {
              formula_ok = false;
              break;
            }
            formula_sum += f.ms;
          }
          if (formula_ok && sample->ms > 0 && std::fabs(formula_sum - sample->ms) / sample->ms > 0.25 &&
              anomalies) {
            WiderIsSlower a;
            a.scope = scope;
            a.candidate_id = candidate_id;
            a.pass_pos = it.ctx_lo;
            a.narrower_rows = it.chunk_rows;
            a.wider_rows = it.chunk_rows;
            a.narrower_ms_per_row = formula_sum / double(std::max(1, it.chunk_rows));
            a.wider_ms_per_row = sample->ms / double(std::max(1, it.chunk_rows));
            a.stage_id = "layer:" + std::to_string(it.layer);
            a.formula_ms = formula_sum;
            a.measured_ms = sample->ms;
            a.is_formula_gap = true;
            anomalies->push_back(a);
          }
        }
        continue;
      }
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
    // Dependency-ordered: every depends_on edge first. In vertical mode a
    // dep on an upload-group stage resolves to that layer's upload group
    // (-1), so chunk compute waits for weight_upload instead of starting
    // at t = 0.
    for (int dep : st.depends_on) {
      const int dep_chunk = (vertical && is_upload_dep(it.layer, dep)) ? -1 : it.chunk;
      start = std::max(start, end_of({it.layer, dep_chunk, dep}));
    }
    // Weight streaming: uploads acquire the exact buffer slot with minimum
    // free time, and hold it until this layer's GPU use releases it. Layer
    // 0's upload and GPU compute never overlap: compute depends on the
    // upload.
    if (st.waits_for_weight_buffer) {
      const int uchunk = vertical ? -1 : it.chunk;
      size_t slot = 0;
      for (size_t i = 1; i < slot_free.size(); ++i) {
        if (slot_free[i] < slot_free[slot]) slot = i;
      }
      start = std::max(start, slot_free[slot]);
      const double end = start + dur;
      held_set(it.layer, uchunk, int(slot));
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
    // Buffer release: in vertical mode only after the last chunk finishes
    // this layer (all chunks share the layer's buffer); other slots are
    // never touched.
    if (st.releases_weight_buffer && (!vertical || it.chunk == chunks - 1)) {
      const int uchunk = vertical ? -1 : it.chunk;
      const int h = held_find(it.layer, uchunk);
      if (h >= 0) slot_free[size_t(h)] = std::max(slot_free[size_t(h)], end);
    }
    set_end(key, end);
  }

  double finish = 0;
  for (const auto& [key, t] : ends) finish = std::max(finish, t);
  // Multi-layer whole-pass samples only cross-check the priced pass: they
  // never replaced a stage, and a large gap is recorded for diagnosis.
  for (const auto* s : cross_checks) {
    if (std::fabs(finish - s->ms) / s->ms > 0.25 && anomalies) {
      WiderIsSlower a;
      a.scope = scope;
      a.candidate_id = candidate_id;
      a.pass_pos = context_pos;
      a.narrower_rows = prompt_rows;
      a.wider_rows = prompt_rows;
      a.narrower_ms_per_row = finish / double(std::max(1, prompt_rows));
      a.wider_ms_per_row = s->ms / double(std::max(1, prompt_rows));
      a.stage_id = "pass";
      a.formula_ms = finish;
      a.measured_ms = s->ms;
      a.is_formula_gap = true;
      anomalies->push_back(a);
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
  const struct Dir {
    uint64_t bytes;
    bool h2d;
    const char* what;
  } dirs[] = {{*e.download_bytes, false, "download"}, {*e.upload_bytes, true, "upload"}};
  for (const auto& d : dirs) {
    if (d.bytes == 0) continue;
    bool interp = false;
    const TimedValue r = speed.pcie_bytes_per_ms.at(d.h2d, true, double(d.bytes), &interp);
    if (r.counted_by == TimeCountedBy::unknown || !finite_positive(r.value)) {
      out.reason = std::string("incomplete estimate: pcie_bytes_per_ms unknown for the switch ") + d.what;
      return out;
    }
    if (r.counted_by != TimeCountedBy::measurement) out.all_measured = false;
    if (r.counted_by == TimeCountedBy::physics_estimate || interp) out.has_estimates = true;
    out.ms += double(d.bytes) / r.value;
    if (speed.copy_start_ms.counted_by == TimeCountedBy::unknown || !std::isfinite(speed.copy_start_ms.value) ||
        speed.copy_start_ms.value < 0) {
      out.reason = "incomplete estimate: copy_start_ms unknown";
      return out;
    }
    if (speed.copy_start_ms.counted_by != TimeCountedBy::measurement) out.all_measured = false;
    if (speed.copy_start_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.copy_start_ms.value;
  }
  // KV that stays in place moves nothing; KV that moves prices as a transfer.
  if (!e.kv_stays_in_place && e.kv_move_bytes > 0) {
    bool interp = false;
    const TimedValue r = speed.pcie_bytes_per_ms.at(false, true, double(e.kv_move_bytes), &interp);
    if (r.counted_by == TimeCountedBy::unknown || !finite_positive(r.value)) {
      out.reason = "incomplete estimate: pcie_bytes_per_ms unknown for the switch KV move";
      return out;
    }
    if (r.counted_by != TimeCountedBy::measurement) out.all_measured = false;
    if (r.counted_by == TimeCountedBy::physics_estimate || interp) out.has_estimates = true;
    out.ms += double(e.kv_move_bytes) / r.value;
    if (speed.copy_start_ms.counted_by == TimeCountedBy::unknown || !std::isfinite(speed.copy_start_ms.value) ||
        speed.copy_start_ms.value < 0) {
      out.reason = "incomplete estimate: copy_start_ms unknown";
      return out;
    }
    if (speed.copy_start_ms.counted_by != TimeCountedBy::measurement) out.all_measured = false;
    if (speed.copy_start_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.copy_start_ms.value;
  }
  if (e.needs_drain || e.needs_rebuild) {
    if (speed.sync_ms.counted_by == TimeCountedBy::unknown || !std::isfinite(speed.sync_ms.value) ||
        speed.sync_ms.value < 0) {
      out.reason = "incomplete estimate: sync_ms unknown";
      return out;
    }
    if (speed.sync_ms.counted_by != TimeCountedBy::measurement) out.all_measured = false;
    if (speed.sync_ms.counted_by == TimeCountedBy::physics_estimate) out.has_estimates = true;
    out.ms += speed.sync_ms.value;
  }
  if (e.needs_graph_capture) {
    if (speed.graph_capture_ms.counted_by == TimeCountedBy::unknown || !std::isfinite(speed.graph_capture_ms.value) ||
        speed.graph_capture_ms.value < 0) {
      out.reason = "incomplete estimate: graph_capture_ms unknown";
      return out;
    }
    if (speed.graph_capture_ms.counted_by != TimeCountedBy::measurement) out.all_measured = false;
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
  for (const RankCandidateQuote& q : in.candidates) {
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

    // Bytes counted by formula or measurement start measured; an estimated
    // byte quote never authorizes execution.
    bool has_estimates = (q.bytes_counted_by == BytesCountedBy::estimate);
    bool all_measured = (q.bytes_counted_by != BytesCountedBy::estimate);
    double current_to_prefill_ms = 0;
    if (q.current_to_prefill) {
      if (in.has_current && (!placement_equal(q.current_to_prefill->from_placement, in.current_placement) ||
                             !placement_equal(q.current_to_prefill->to_placement, q.prefill.placement))) {
        refuse(id, "edge mismatch: current_to_prefill runs a different placement change");
        continue;
      }
      SwitchPrice s = price_switch(*q.current_to_prefill, in.speed);
      if (!s.ok) {
        refuse(id, s.reason);
        continue;
      }
      current_to_prefill_ms = s.ms;
      has_estimates = has_estimates || s.has_estimates;
      all_measured = all_measured && s.all_measured;
    }
    PhasePrice pre;
    pre.ok = true;
    const size_t anomalies_before_prefill = anomalies ? anomalies->size() : 0;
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
    double prefill_to_decode_ms = 0;
    if (decode_runs && q.prefill_to_decode) {
      if (!placement_equal(q.prefill_to_decode->from_placement, q.prefill.placement) ||
          !placement_equal(q.prefill_to_decode->to_placement, q.decode.placement)) {
        refuse(id, "edge mismatch: prefill_to_decode runs a different placement change");
        continue;
      }
      SwitchPrice s2 = price_switch(*q.prefill_to_decode, in.speed);
      if (!s2.ok) {
        refuse(id, s2.reason);
        continue;
      }
      prefill_to_decode_ms = s2.ms;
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
    const double switch_ms = current_to_prefill_ms + prefill_to_decode_ms;
    const double ttft_ms = current_to_prefill_ms + prefill_ms + prefill_to_decode_ms;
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
    c.prefill = q.prefill.placement;
    c.decode = q.decode.placement;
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
    c.covered = !has_estimates && all_measured;
    // Any formula gap priced for this candidate marks it for diagnosis.
    // Marking never alters the order.
    if (anomalies) {
      for (size_t i = anomalies_before_prefill; i < anomalies->size(); ++i) {
        const auto& a = (*anomalies)[i];
        if (a.is_formula_gap && a.candidate_id == q.candidate_id) {
          c.timing_looks_wrong = true;
          break;
        }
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
  // Bounded short list PER bucket: for each bucket [prompt_lo, prompt_hi),
  // every ranked candidate's fixed/per-row cost model is evaluated at BOTH
  // endpoints, and the best distinct candidates (up to 4) enter that bucket.
  // A candidate outside the global build top-4 that wins in Bucket 0 still
  // enters Bucket 0. Rankings that cross inside a bucket are evaluated inline
  // at lookup.
  auto cost_at = [&](const OffloadCandidate& c, int prompt_rows) {
    const double per_row = (c.prefill_ms ? *c.prefill_ms : 0.0) / build_rows;
    return c.switch_ms + c.decode_ms + per_row * double(prompt_rows);
  };
  for (auto& bucket : t.buckets) {
    std::vector<const OffloadCandidate*> order;
    order.reserve(ranked.size());
    for (const auto& c : ranked) {
      if (c.whole_ms) order.push_back(&c);
    }
    auto best_at = [&](int prompt_rows) {
      const OffloadCandidate* best = nullptr;
      double best_cost = 0;
      for (const auto* c : order) {
        // Skip candidates already entered for this bucket (distinct list).
        bool entered = false;
        for (const auto& e : bucket.entries) {
          if (e.candidate_id == c->candidate_id) {
            entered = true;
            break;
          }
        }
        if (entered) continue;
        const double cost = cost_at(*c, prompt_rows);
        if (!best || cost < best_cost) {
          best = c;
          best_cost = cost;
        }
      }
      return best;
    };
    for (int n = 0; n < 4; ++n) {
      // Alternate endpoints so both ends of the bucket shape the list.
      const OffloadCandidate* pick = (n % 2 == 0) ? best_at(bucket.prompt_lo) : best_at(bucket.prompt_hi);
      if (!pick) pick = best_at((bucket.prompt_lo + bucket.prompt_hi) / 2);
      if (!pick) break;
      BestCandidateTable::Entry e;
      e.candidate_id = pick->candidate_id;
      e.quote_epoch = pick->quote_epoch;
      e.quote_id = pick->quote_id;
      e.prefill = pick->prefill;
      e.decode = pick->decode;
      e.rows_per_pass = pick->rows_per_pass;
      e.fixed_ms = pick->switch_ms + pick->decode_ms;
      e.per_row_ms = (pick->prefill_ms ? *pick->prefill_ms : 0.0) / double(std::max(1, in.workload.prompt_rows));
      e.has_estimates = pick->has_estimates;
      e.authorized_for_execution = pick->authorized_for_execution;
      bucket.entries.push_back(std::move(e));
    }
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
  // Out-of-range prompts never clamp past max_prompt_rows: invalidate.
  if (table.bucket_rows <= 0 || size_t(q.workload.prompt_rows / table.bucket_rows) >= table.buckets.size()) {
    out.reason = "prompt_rows outside table range";
    return out;
  }
  const size_t b = size_t(q.workload.prompt_rows / table.bucket_rows);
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
