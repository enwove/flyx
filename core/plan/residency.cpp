// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <tuple>

namespace flyx::plan {

namespace {

// Transfer ms/byte for a host/disk -> device read of `bytes` bytes using SpeedTable's measured series
// and monotonic two-rule bounds (accepting both exact measurements and valid two-rule interpolations;
// only TimeCountedBy::unknown refuses as unmeasured).
std::optional<double> transfer_ms_per_byte(const SpeedTable& speed,
                                           const std::vector<LogicalMeasurementSeries>& series_index,
                                           MemoryLocation loc, double bytes) {
  if (!(bytes > 0) || !std::isfinite(bytes)) return std::nullopt;
  if (loc == MemoryLocation::disk) {
    for (const auto& ls : series_index) {
      if (ls.broken || ls.varies != MeasurementSeries::Varies::bytes ||
          ls.device != interfaces::WorkStage::Device::disk) {
        continue;
      }
      const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes);
      if (b.ok && b.bound_ms > 0) return b.bound_ms / bytes;
    }
    if (speed.disk_read_bytes_per_ms.counted_by != TimeCountedBy::unknown &&
        speed.disk_read_bytes_per_ms.value > 0) {
      return 1.0 / speed.disk_read_bytes_per_ms.value;
    }
    return std::nullopt;
  }
  const bool pinned = (loc != MemoryLocation::pageable_ram);
  const HostMemoryClass hmc = pinned ? HostMemoryClass::pinned : HostMemoryClass::pageable;
  for (const auto& ls : series_index) {
    if (ls.broken || ls.varies != MeasurementSeries::Varies::bytes ||
        ls.device != interfaces::WorkStage::Device::pcie_h2d || ls.host_memory_class != hmc) {
      continue;
    }
    const TwoRuleSeriesBound b = evaluate_two_rule_series_bound(ls, bytes);
    if (b.ok && b.bound_ms > 0) return b.bound_ms / bytes;
  }
  bool interpolated = false;
  const SpeedTableValue v = speed.pcie.at(/*h2d=*/true, pinned, bytes, &interpolated);
  if (v.counted_by == TimeCountedBy::unknown || !(v.value > 0)) return std::nullopt;
  return 1.0 / v.value;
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
    double ratio = 0;  // total time saved per byte (total_committed common to all, order equivalent)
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
    auto ms_per_byte = transfer_ms_per_byte(speed, series_index, src_loc, double(b.bytes));
    if (!ms_per_byte) continue;  // unmeasured transfer refuses this block (never guessed)
    // Time saved per round at width R scales with rows (linear upper bound: KV reads every row; expert touches
    // <= R * top_k). Summed over the measured distribution, divided by committed tokens (common) and bytes.
    double total_ms = 0;
    for (const auto& d : dist) {
      if (d.rows <= 0 || d.accepted_tokens <= 0 || d.count == 0) continue;
      total_ms += double(d.count) * (*ms_per_byte) * double(b.bytes) * double(d.rows) * b.hit_rate;
    }
    if (!(total_ms > 0)) continue;
    ranked.push_back(Ranked{i, b.bytes, total_ms / double(b.bytes), total_ms});
  }
  std::sort(ranked.begin(), ranked.end(), [&](const Ranked& a, const Ranked& b) {
    if (a.ratio != b.ratio) return a.ratio > b.ratio;
    return blocks[a.idx].layer < blocks[b.idx].layer;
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
