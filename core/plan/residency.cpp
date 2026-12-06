// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/residency.h"

#include <algorithm>
#include <cmath>

namespace flyx::plan {

namespace {

// PCIe bytes/ms for a host->device copy of `bytes` bytes (pinned). Unknown (no measured point) -> nullopt:
// unmeasured refuses, never guessed.
std::optional<double> pcie_h2d_pinned_ms_per_byte(const SpeedTable& speed, double bytes) {
  if (!(bytes > 0)) return std::nullopt;
  bool interpolated = false;
  const SpeedTableValue v = speed.pcie.at(/*h2d=*/true, /*pinned=*/true, bytes, &interpolated);
  if (v.counted_by != TimeCountedBy::measurement || !(v.value > 0)) return std::nullopt;
  // v.value is bytes/ms; ms per byte is its reciprocal.
  return 1.0 / v.value;
}

}  // namespace

ResidencyResult choose_residency(const MemoryTable& table, const SpeedTable& speed, const ResidencyInput& in) {
  ResidencyResult out;
  out.seam = kResidencySeamName;
  out.layers.assign(size_t(std::max(0, in.n_layers)), LayerResidency{});
  (void)table;  // Block bytes/timing arrive as plain data in `in.blocks`; the table ledger versions the decision
                // (callers pass the table whose entries sized the blocks). No backend calls, no clocks here.
  if (in.n_layers <= 0) {
    out.note = "no layers";
    return out;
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
  struct Ranked {
    size_t idx = 0;
    double ratio = 0;  // total time saved per byte (total_committed common to all, order equivalent)
    double total_ms = 0;
  };
  std::vector<Ranked> ranked;
  ranked.reserve(in.blocks.size());
  for (size_t i = 0; i < in.blocks.size(); ++i) {
    const ResidencyBlock& b = in.blocks[i];
    if (b.layer < 0 || b.layer >= in.n_layers || b.bytes == 0) continue;
    if (!(b.hit_rate > 0)) continue;
    auto ms_per_byte = pcie_h2d_pinned_ms_per_byte(speed, double(b.bytes));
    if (!ms_per_byte) continue;  // unmeasured transfer refuses this block (never guessed)
    // Time saved per round at width R scales with rows (linear upper bound: KV reads every row; expert touches
    // <= R * top_k). Summed over the measured distribution, divided by committed tokens (common) and bytes.
    double total_ms = 0;
    for (const auto& d : dist) {
      if (d.rows <= 0 || d.accepted_tokens <= 0 || d.count == 0) continue;
      total_ms += double(d.count) * (*ms_per_byte) * double(b.bytes) * double(d.rows) * b.hit_rate;
    }
    if (!(total_ms > 0)) continue;
    ranked.push_back(Ranked{i, total_ms / double(b.bytes), total_ms});
  }
  std::sort(ranked.begin(), ranked.end(), [](const Ranked& a, const Ranked& b) { return a.ratio > b.ratio; });
  std::vector<char> taken(in.blocks.size(), 0);
  for (const auto& r : ranked) {
    const ResidencyBlock& b = in.blocks[r.idx];
    if (b.bytes <= remaining) {
      remaining -= b.bytes;
      taken[r.idx] = 1;
    }
  }
  for (size_t i = 0; i < in.blocks.size(); ++i) {
    if (!taken[i]) continue;
    const ResidencyBlock& b = in.blocks[i];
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
