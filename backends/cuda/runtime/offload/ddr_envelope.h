// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

namespace flyx::cuda {
struct DdrPoint {
  int cpu_threads = 0;
  double gpu_read = 0, cpu_read = 0;  // bytes per second in the same interval
  double cpu_alone = 0;
};
struct DdrEnvelope {
  std::vector<DdrPoint> points;  // first point: GPU alone
};
DdrEnvelope machine_ddr_envelope(bool verbose);
}  // namespace flyx::cuda
