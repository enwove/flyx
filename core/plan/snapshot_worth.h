// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "core/plan/hardware_speeds.h"

namespace flyx::plan {

// Whether a checkpoint is worth a snapshot in host memory (SnapshotStore): what restoring it saves, recomputing its
// tokens, against what it costs, copying it to host memory and back, priced at the rates the device measured
// (snapshot_worth).
//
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
inline SnapshotRates planned_snapshot_rates(const HardwareSpeeds& speeds, int pass_rows) {
  SnapshotRates r;
  if (speeds.is_cpu_backend) return r;
  r.save_bytes_per_ms = speeds.pcie_d2h_bytes_per_ms;
  r.load_bytes_per_ms = speeds.pcie_h2d_bytes_per_ms;
  r.recompute_flops_per_ms = speeds.effective_flops_per_ms(std::max(pass_rows, 1));
  return r;
}

// Those rates where the device measured each of them, else none.
inline SnapshotRates measured_snapshot_rates(const HardwareSpeeds& speeds, int pass_rows) {
  auto measured = [&speeds](SpeedParam p) {
    return speeds.param_stamps[size_t(p)].source != ParamProvenance::kPrior;
  };
  return measured(SpeedParam::pcie_d2h) && measured(SpeedParam::pcie_h2d) &&
                 measured(SpeedParam::gpu_compute)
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

}  // namespace flyx::plan
