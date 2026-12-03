// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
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
};
// The machine's envelope, measured once and kept in the profile folder: the CPU as `o` gives it (the core ledger's
// brand and quota).
DdrEnvelope machine_ddr_envelope(const BackendOptions& o, bool verbose);
// Read-only cache lookup for estimate_load(): returns 1 when a non-empty cached envelope is available in memory or on
// disk, -1 when uncached or unavailable. Never runs measure(), allocates pinned memory, or writes disk.
int cached_ddr_envelope_available(const BackendOptions& o);
// Number of live DDR envelope calibrations performed in this process (diagnostic counter for tests).
uint64_t ddr_envelope_measure_count();
}  // namespace flyx::cuda
