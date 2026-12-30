// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The backend options the unified planner follows: where it may compute, and how much it may pin.
#pragma once

#include <cstdint>
#include <string>

namespace flyx::exec {

struct PlacementOptions {
  bool allow_host_compute = true;   // expert_path=mapped forbids it
  bool force_host_compute = false;  // expert_path=hybrid, dense_cpu=1
  bool disable_dense_cpu = false;   // dense_cpu=0
  int64_t pinned_host_mb = -1;      // pinned_host_mb; -1: not given, or not a number of MB
};

PlacementOptions placement_options(const std::string& backend_options);

}  // namespace flyx::exec
