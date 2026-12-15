// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Load-time probes for the planner. Static machine measurements are cached on disk.
#pragma once

#include <optional>
#include <string>

#include "core/interfaces/hardware_metrics.h"
#include "core/interfaces/model.h"
#include "core/plan/hardware_speeds.h"
#include "core/plan/step_work.h"
#include "flyx/backend_abi.h"

namespace flyx::exec {

struct HardwareProbeRequest {
  const flyx_backend_api* api = nullptr;
  flyx_bmodel* bmodel = nullptr;
  const interfaces::Model* model = nullptr;
  const plan::ExactStepWorkModel* step_work = nullptr;
  std::optional<plan::VmmCostModel> vmm_cost;
  double plain_round_ms = 0.0;
  std::string cache_dir;
};

plan::HardwareSpeeds probe_hardware(const HardwareProbeRequest& req, bool* cached = nullptr);

}  // namespace flyx::exec
