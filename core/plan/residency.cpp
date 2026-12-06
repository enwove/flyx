// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

namespace flyx::plan {

namespace {

// Strict measured transfer ms/byte lookup (offload-plan.md Sections 0, 4, 9):
// Accepts ONLY real measured SpeedTable points (TimeCountedBy::measurement with sample_count > 0)
// and valid monotonic two-rule bounds derived strictly from measured points.
// NEVER accepts TimeCountedBy::physics_estimate, TimeCountedBy::unknown, or 0-sample points.
std::optional<double> measured_series_ms_per_byte(const std::vector<LogicalMeasurementSeries>& series_index,
                                                  interfaces::WorkStage::Device dev,
                                                  std::optional<HostMemoryClass> hmc, double bytes) {
  for (const auto& ls : series_index) {
    if (ls.broken || ls.varies != MeasurementSeries::Varies::bytes || ls.device != dev) continue;
    if (hmc.has_value() && ls.host_memory_class != *hmc) continue;
    if (ls.points.empty()) continue;
    bool all_sampled = true;
    for (const auto& pt : ls.points) {
      if (pt.sample_count <= 0 || !(pt.ms > 0) || !(pt.work > 0)) {
        all_sampled = false;
        break;
      }
    }
    if (!all_sampled) continue;
    // Exact measured point hit:
    for (const auto& pt : ls.points) {
      if (pt.work == bytes) return pt.ms / bytes;
    }
    // Valid monotonic two-rule bound strictly over measured points:
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes);
    if (b.ok && b.bound_ms > 0 && b.sample_count > 0) return b.bound_ms / bytes;
  }
  return std::nullopt;
}

std::optional<double> transfer_ms_per_byte(const SpeedTable& speed,
                                           const std::vector<LogicalMeasurementSeries>& series_index,
                                           MemoryLocation loc, double bytes, std::string* missing_scope) {
  if (!(bytes > 0) || !std::isfinite(bytes)) return std::nullopt;
  if (loc == MemoryLocation::disk) {
    if (auto r = measured_series_ms_per_byte(series_index, interfaces::WorkStage::Device::disk, std::nullopt, bytes)) {
      return r;
    }
    if (speed.disk_read_bytes_per_ms.counted_by == TimeCountedBy::measurement &&
        speed.disk_read_bytes_per_ms.sample_count > 0 &&
        std::isfinite(speed.disk_read_bytes_per_ms.value) &&
        speed.disk_read_bytes_per_ms.value > 0) {
      return 1.0 / speed.disk_read_bytes_per_ms.value;
    }
    if (missing_scope) {
      *missing_scope = "disk_read bytes=" + std::to_string(uint64_t(bytes));
    }
    return std::nullopt;
  }
  const bool pinned = (loc != MemoryLocation::pageable_ram);
  const HostMemoryClass hmc = pinned ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  if (auto r = measured_series_ms_per_byte(series_index, interfaces::WorkStage::Device::pcie_h2d, hmc, bytes)) {
    return r;
  }
  if (missing_scope) {
    *missing_scope = std::string("pcie_h2d ") + (pinned ? "pinned" : "pageable") +
                     " bytes=" + std::to_string(uint64_t(bytes));
  }
  return std::nullopt;
}

std::tuple<int, int, int> block_entry_key(int layer, ResidencyBlock::Kind kind, int expert) {
  const int kind_ord = (kind == ResidencyBlock::Kind::kDense)
                           ? 0
                           : (kind == ResidencyBlock::Kind::kExpert ? 1 : 2);
  return {layer, kind_ord, kind == ResidencyBlock::Kind::kExpert ? expert : -1};
}

}  // namespace

ResidencyResult choose_residency(const MemoryTable& table, const SpeedTable& speed, const ResidencyInput& in) {
  ResidencyResult out;
  out.seam = kResidencySeamName;
  out.layers.assign(size_t(std::max(0, in.n_layers)), LayerResidency{});
  if (in.n_layers <= 0) {
    out.note = "no layers";
    return out;
  }

  // Consult MemoryTable entries for authoritative block sizes and storage classes (no backend calls, no clocks).
  std::map<std::tuple<int, int, int>, const MemoryEntry*> table_index;
  for (const auto& e : table.entries()) {
    if (e.drafter_id >= 0) continue;
    int kind_ord = -1;
    if (e.kind == MemoryEntry::Kind::whole_layer) kind_ord = 0;
    else if (e.kind == MemoryEntry::Kind::moe_expert) kind_ord = 1;
    else if (e.kind == MemoryEntry::Kind::kv_part) kind_ord = 2;
    else continue;
    const auto key = std::make_tuple(e.layer, kind_ord, kind_ord == 1 ? e.expert : -1);
    auto it = table_index.find(key);
    if (it == table_index.end() || e.bytes > it->second->bytes) {
      table_index[key] = &e;
    }
  }

  std::vector<ResidencyBlock> blocks = in.blocks;
  if (blocks.empty() && !table.entries().empty()) {
    for (const auto& e : table.entries()) {
      if (e.drafter_id >= 0 || e.layer < 0 || e.layer >= in.n_layers || e.bytes == 0) continue;
      ResidencyBlock b;
      b.layer = e.layer;
      b.bytes = e.bytes;
      b.hit_rate = 1.0;
      if (e.kind == MemoryEntry::Kind::whole_layer) {
        b.kind = ResidencyBlock::Kind::kDense;
      } else if (e.kind == MemoryEntry::Kind::moe_expert) {
        b.kind = ResidencyBlock::Kind::kExpert;
        b.expert = e.expert;
      } else if (e.kind == MemoryEntry::Kind::kv_part) {
        b.kind = ResidencyBlock::Kind::kKvChunk;
      } else {
        continue;
      }
      blocks.push_back(b);
    }
  }

  // Distribution: measured where available, else the declared first-load scenario (plain decode: 1 row,
  // 1 token per round). The draft cap checks workspace fit only and never enters the average width.
  std::vector<ResidencyRoundDist> dist = in.dist;
  if (dist.empty()) {
    dist.push_back(ResidencyRoundDist{1, 1, 1});
    out.note = "first load: declared scenario \"plain decode: 1 row, 1 token per round\"";
  } else {
    out.note = "measured round-width distribution";
  }
  (void)in.draft_cap_rows;  // workspace fit only (reserved below); never used as an average width.
  uint64_t total_committed = 0;
  for (const auto& d : dist) {
    if (d.rows <= 0 || d.accepted_tokens <= 0 || d.count == 0) continue;
    total_committed += uint64_t(d.accepted_tokens) * d.count;
  }
  if (total_committed == 0) {
    out.note += "; empty distribution commits nothing";
    return out;
  }
  if (in.workspace_bytes + in.committed_state_bytes > in.vram_budget_bytes) {
    out.note += "; workspace + committed state exceeds VRAM budget";
    return out;
  }
  uint64_t remaining = in.vram_budget_bytes - in.workspace_bytes - in.committed_state_bytes;
  const std::vector<LogicalMeasurementSeries> series_index = build_measurement_series_index(speed);

  struct Ranked {
    size_t idx = 0;
    uint64_t bytes = 0;
    double ratio = 0;  // total time saved per byte per committed token
    double total_ms = 0;
  };
  std::vector<Ranked> ranked;
  ranked.reserve(blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    ResidencyBlock& b = blocks[i];
    if (b.layer < 0 || b.layer >= in.n_layers) continue;
    MemoryLocation src_loc = MemoryLocation::pinned_ram;
    if (const auto it = table_index.find(block_entry_key(b.layer, b.kind, b.expert)); it != table_index.end()) {
      if (b.bytes == 0 && it->second->bytes > 0) b.bytes = it->second->bytes;
      if (it->second->location == MemoryLocation::pageable_ram || it->second->location == MemoryLocation::disk) {
        src_loc = it->second->location;
      }
    }
    if (b.bytes == 0 || !(b.hit_rate > 0)) continue;
    std::string scope;
    auto ms_per_byte = transfer_ms_per_byte(speed, series_index, src_loc, double(b.bytes), &scope);
    if (!ms_per_byte) {
      // Unmeasured transfer refuses this block honestly naming the missing scope (never guessed).
      out.ok = false;
      if (!scope.empty() &&
          std::find(out.missing_scopes.begin(), out.missing_scopes.end(), scope) == out.missing_scopes.end()) {
        out.missing_scopes.push_back(scope);
      }
      continue;
    }
    // Non-resident work time summed over the measured round-width distribution, divided by committed tokens and bytes.
    // - kDense / kKvChunk: layer weights or KV chunk streamed once per round, scaled by the layer's deterministic
    //   read fraction (full=1.0, window=window/ctx, sparse=budget/ctx) and round width.
    // - kExpert: when has_measured_hit, use measured hit rate (from >= 2 router samples); otherwise Section 6's
    //   physical upper bound (min(1.0, r * top_k) = 1.0 when r * top_k >= 1; never uniform 1/E).
    double total_ms = 0;
    for (const auto& d : dist) {
      if (d.rows <= 0 || d.accepted_tokens <= 0 || d.count == 0) continue;
      double round_factor = 1.0;
      if (b.kind == ResidencyBlock::Kind::kExpert) {
        const double touch_prob = b.has_measured_hit
                                      ? std::clamp(b.hit_rate * double(d.rows), 0.0, 1.0)
                                      : std::clamp(b.hit_rate * double(d.rows) * double(std::max(1, b.top_k)), 0.0, 1.0);
        round_factor = touch_prob;
      } else {
        round_factor = double(d.rows) * b.hit_rate;
      }
      total_ms += double(d.count) * (*ms_per_byte) * double(b.bytes) * round_factor;
    }
    if (!(total_ms > 0)) continue;
    const double ratio = (total_ms / double(total_committed)) / double(b.bytes);
    ranked.push_back(Ranked{i, b.bytes, ratio, total_ms});
  }
  if (!out.ok) {
    out.note += "; unmeasured_scope: ";
    for (size_t i = 0; i < out.missing_scopes.size(); ++i) {
      if (i > 0) out.note += ", ";
      out.note += out.missing_scopes[i];
    }
    return out;
  }
  std::sort(ranked.begin(), ranked.end(), [&](const Ranked& a, const Ranked& b) {
    if (a.ratio != b.ratio) return a.ratio > b.ratio;
    const auto& ba = blocks[a.idx];
    const auto& bb = blocks[b.idx];
    if (ba.layer != bb.layer) return ba.layer < bb.layer;
    if (ba.kind != bb.kind) return int(ba.kind) < int(bb.kind);
    return ba.expert < bb.expert;
  });
  std::vector<char> taken(blocks.size(), 0);
  for (const auto& r : ranked) {
    if (r.bytes <= remaining) {
      remaining -= r.bytes;
      taken[r.idx] = 1;
    } else {
      break;  // offload-plan.md Section 9 Step 3: stop when the next highest-ratio block does not fit.
    }
  }
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (!taken[i]) continue;
    const ResidencyBlock& b = blocks[i];
    LayerResidency& lr = out.layers[size_t(b.layer)];
    if (b.kind == ResidencyBlock::Kind::kDense) {
      lr.dense_on_device = true;
    } else if (b.kind == ResidencyBlock::Kind::kExpert) {
      lr.resident_experts += 1;
    } else {
      lr.kv_device_positions += int(b.kv_positions);
    }
  }
  return out;
}

std::vector<LayerResidency> resplit(const std::vector<LayerResidency>& current, const ResidencyInput& in) {
  (void)in;  // v1: no re-split; the input boundaries stand.
  // Second implementation (no backend change): Session::relayout (whole filled state down and back up, sequence
  // remade, graphs recaptured, all measured). A backend in-place remap would make a third that moves only the
  // crossing positions. Never re-splits for a prefill's width.
  return current;
}

}  // namespace flyx::plan
