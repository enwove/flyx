// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Load-time probes for the planner. The machine's own rates are kept on disk (interfaces::kept_rate_readings).
#pragma once

#include <optional>
#include <string>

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
  std::string cache_dir;  // the folder of the kept rates (empty: measured now, none kept)
};

plan::HardwareSpeeds probe_hardware(const HardwareProbeRequest& req);

// What the backend says of `bm` on this machine (flyx_plan_facts, cold_layer_caps) into `speeds`: at the load's probe,
// and again once the weights are bound, when it knows more (each layer's cold caps, what a gather of cold experts
// costs, a prompt pass's read in place).  A rate the rounds have observed since stays theirs.  A fact that changed
// bumps speeds->version, which every kept plan is keyed by.
void read_backend_facts(const flyx_backend_api& api, flyx_bmodel* bm, plan::HardwareSpeeds* speeds);

}  // namespace flyx::exec
