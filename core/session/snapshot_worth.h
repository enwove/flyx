// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Whether a checkpoint is worth a snapshot in host memory (SnapshotStore): what restoring it saves, recomputing its
// tokens, against what it costs, copying it to host memory and back, priced at the rates the device measured.  And
// whether the state of a conversation at rest is worth its room on the device.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "core/plan/hardware_speeds.h"

namespace flyx {

// A checkpoint of this many tokens or more is worth its snapshot on any device: restoring it skips at least one whole
// prompt pass of the engine's default width (min(256, context) rows), which a snapshot is kept to skip.  Below it only
// the device's measured rates keep one (snapshot_worth), never a guess.
inline constexpr size_t kSnapshotFloorTokens = 256;

// The rates a snapshot below the floor is priced at.  Unpriced (all 0) where any was never measured: a backend of
// fixed rates (cpu_ref's are priors), or a device whose prompt passes calibration has not observed yet (the GEMM rate
// is seeded from the memory's until then).
struct SnapshotRates {
  double save_bytes_per_ms = 0.0;       // device to pinned host memory
  double load_bytes_per_ms = 0.0;       // pinned host memory to device
  double recompute_flops_per_ms = 0.0;  // a prompt pass's GEMM rate at its width
  bool priced() const { return save_bytes_per_ms > 0.0 && load_bytes_per_ms > 0.0 && recompute_flops_per_ms > 0.0; }
};

// `speeds`' rates for snapshots, of prompt passes of `pass_rows` rows, as the planner prices a layout with them: seeds
// where nothing was measured yet.  The caller holds what guards `speeds` against online calibration
// (Engine::resource_plan_mu()).
inline SnapshotRates planned_snapshot_rates(const plan::HardwareSpeeds& speeds, int pass_rows) {
  SnapshotRates r;
  if (speeds.is_cpu_backend) return r;
  r.save_bytes_per_ms = speeds.pcie_d2h_bytes_per_ms;
  r.load_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  r.recompute_flops_per_ms = speeds.effective_flops_per_ms(std::max(pass_rows, 1));
  return r;
}

// Those rates where the device measured each of them, else none.
inline SnapshotRates measured_snapshot_rates(const plan::HardwareSpeeds& speeds, int pass_rows) {
  auto measured = [&speeds](plan::SpeedParam p) {
    return speeds.param_stamps[size_t(p)].source != plan::ParamProvenance::kPrior;
  };
  return measured(plan::SpeedParam::pcie_d2h) && measured(plan::SpeedParam::pcie_h2d) &&
                 measured(plan::SpeedParam::gpu_compute)
             ? planned_snapshot_rates(speeds, pass_rows)
             : SnapshotRates{};
}

// Whether a checkpoint of `tokens` tokens is worth its snapshot of `bytes`, recomputing its tokens taking
// `recompute_flops`: at the floor or past it always; below it where `rates` are measured and the snapshot's copy out
// and back costs less than recomputing the tokens in a pass that runs anyway (its GEMMs alone: the pass's weight
// reads and launches are paid either way, so a snapshot is never kept on a price that flatters it).
inline bool snapshot_worth(size_t tokens, double recompute_flops, uint64_t bytes, const SnapshotRates& rates) {
  if (tokens >= kSnapshotFloorTokens) return true;
  if (tokens == 0 || !rates.priced() || !(recompute_flops > 0.0)) return false;
  const double copy_ms = double(bytes) / rates.save_bytes_per_ms + double(bytes) / rates.load_bytes_per_ms;
  return recompute_flops / rates.recompute_flops_per_ms > copy_ms;
}

// How many of the conversations at rest to park for a request: the number that saves it the most beyond what their
// states' way out and back costs.  They leave the least recently used first; round_trip_ms[i] is the cost of the i-th
// alone, and saved_ms(n) what the request saves with the first n gone (nullopt: not known).
template <typename SavedMs>
size_t conversations_to_park(const std::vector<double>& round_trip_ms, SavedMs&& saved_ms) {
  size_t best = 0;
  double best_ms = 0.0, cost = 0.0;
  for (const double ms : round_trip_ms) cost += ms;
  for (size_t n = round_trip_ms.size(); n > 0; cost -= round_trip_ms[--n]) {
    const std::optional<double> saved = saved_ms(n);
    if (!saved) continue;
    if (*saved <= round_trip_ms.front()) break;  // fewer of them save no more: none pays for the first
    if (*saved - cost > best_ms) best = n, best_ms = *saved - cost;
  }
  return best;
}

}  // namespace flyx
