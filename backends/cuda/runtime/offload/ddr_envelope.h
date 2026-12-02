// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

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
}  // namespace flyx::cuda
