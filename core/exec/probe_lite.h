// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Probe-lite: fast load-time hardware speed anchor measurement for HardwareSpeeds (core/plan/hardware_speeds.h).
//
// Replaces the 3.7k-line Track-A startup_measurement stack: probes only physical hardware rates (PCIe H2D/D2H,
// CPU pageable->pinned staging, GPU direct host_read, CPU cold-expert throughput, and effective GPU bandwidth/FLOP/s
// anchored on the model's real timed calibration rounds) in well under a second, then lets online async
// ExecutionMetrics refine the table while serving.
#pragma once

#include <optional>
#include <span>
#include <string>

#include "core/interfaces/model.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/step_work.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

struct ProbeLiteInputs {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bmodel = nullptr;
  const interfaces::Model* model = nullptr;
  const plan::ExactStepWorkModel* step_work = nullptr;
  std::optional<plan::VmmCostModel> vmm_cost;
  // Already-measured plain decode round time (ms) from load round calibration (0 if unavailable).
  double plain_round_ms = 0.0;
  // Optional measured short prefill pass (rows, ms) if already timed during load.
  int measured_prefill_rows = 0;
  double measured_prefill_ms = 0.0;
  int max_ctx = 8192;
  // Optional directory for caching static machine-level hardware ceilings (PCIe H2D/D2H, CPU staging BW).
  // Dynamic / per-model rates (host_read, cpu_cold, GPU compute/HBM efficiency) remain live and online-refined.
  std::string cache_dir;
};

// Populate HardwareSpeeds from fast hardware probes (< 300 ms) + already-measured backend rates.
// Always produces a valid HardwareSpeeds on both CUDA and cpu_ref backends (zero unmeasured-kernel failures).
bool run_probe_lite(const ProbeLiteInputs& in, plan::HardwareSpeeds* out, std::string* err = nullptr);

}  // namespace flyx::exec
