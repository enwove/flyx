// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <vector>

namespace flyx::cuda {
struct BackendOptions;
struct DdrPoint {
  int cpu_threads = 0;
  double gpu_read = 0, cpu_read = 0;  // bytes per second in the same interval
  double cpu_alone = 0;
};
struct DdrEnvelope {
  std::vector<DdrPoint> points;  // first point: GPU alone

  // The link probe and the first DDR point time the same coalesced mapped read in isolation.
  // Use the best solo sample for the planner. Keep the contention curve's paired readings intact.
  double best_mapped_read(double link_read) const {
    return points.empty() ? link_read : std::max(link_read, points.front().gpu_read);
  }
};
// The machine's envelope, measured once and kept in the profile folder: the CPU as `o` gives it (the core ledger's
// brand and quota).
DdrEnvelope machine_ddr_envelope(const BackendOptions& o, bool verbose);

// The most CPU threads reading host memory beside which the GPU's reads of it keep `keep` of their rate alone (the
// first point), at every count measured up to them: how many threads a staging copy may take while the GPU's DMA reads
// the staged bytes.  0 where the envelope does not say (fewer than two points, or no rate alone).
inline int threads_beside_gpu_reads(const DdrEnvelope& e, double keep = 0.95) {
  if (e.points.size() < 2 || !(e.points[0].gpu_read > 0)) return 0;
  int threads = 0;
  for (size_t i = 1; i < e.points.size(); ++i) {
    if (!(e.points[i].gpu_read >= keep * e.points[0].gpu_read)) break;
    threads = std::max(threads, e.points[i].cpu_threads);
  }
  return threads;
}
}  // namespace flyx::cuda
