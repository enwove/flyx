// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/probe_lite.h"

#include "core/exec/hardware_probe_registry.h"

namespace flyx::exec {

bool run_probe_lite(const ProbeLiteInputs& in, plan::HardwareSpeeds* out, std::string* err) {
  HardwareProbeRequest req;
  req.api = in.api;
  req.bmodel = in.bmodel;
  req.model = in.model;
  req.step_work = in.step_work;
  req.vmm_cost = in.vmm_cost;
  req.plain_round_ms = in.plain_round_ms;
  req.measured_prefill_rows = in.measured_prefill_rows;
  req.measured_prefill_ms = in.measured_prefill_ms;
  req.max_ctx = in.max_ctx;
  req.cache_dir = in.cache_dir;
  HardwareProbeRegistry registry;
  return registry.populate(req, out, nullptr, err);
}

}  // namespace flyx::exec
