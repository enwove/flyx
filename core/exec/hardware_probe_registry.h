// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Declarative single-source hardware probe registry implementing core/interfaces/hardware_metrics.h.
// Each probe_group runs at most once per machine/process (memoized + unified hw_profile_v2 disk cache) and feeds
// every hardware rate into plan::HardwareSpeeds with zero duplicate probes across core/exec.
#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_set>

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
  int measured_prefill_rows = 0;
  double measured_prefill_ms = 0.0;
  int max_ctx = 8192;
  std::string cache_dir;
};

struct HardwareProbeAudit {
  bool cache_hit = false;
  size_t probe_groups_executed = 0;
  std::unordered_set<std::string> executed_groups;
};

// Single-source hardware profiler: executes each probe_group at most once, persists static machine profiles to
// hw_profile_v2_<hash>.txt, and populates HardwareSpeeds with real measured rates (HBM D2D, PCIe H2D/D2H,
// CPU 1T/MT staging, mapped host_read, active-rounds CPU cold BW + FLOP/s, gather overhead, and DDR contention).
class HardwareProbeRegistry {
 public:
  bool populate(const HardwareProbeRequest& req, plan::HardwareSpeeds* out, HardwareProbeAudit* audit = nullptr,
                std::string* err = nullptr);

  size_t probe_runs_for_group(const std::string& group) const;
  void reset_session_memo();

 private:
  std::unordered_set<std::string> executed_groups_;
  size_t total_group_runs_ = 0;
};

}  // namespace flyx::exec
