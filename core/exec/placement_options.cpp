// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/exec/placement_options.h"

#include <cstdlib>

#include "core/interfaces/options.h"

namespace flyx::exec {

PlacementOptions placement_options(const std::string& backend_options) {
  const auto get = [&](const char* key) -> std::string { return interfaces::backend_opt_get(backend_options, key); };
  const std::string hybrid = get("expert_hybrid"), path = get("expert_path"), dense = get("dense_cpu");
  PlacementOptions o;
  o.allow_host_compute = hybrid != "0" && path != "mapped";
  o.force_host_compute = hybrid == "1" || hybrid == "2" || path == "hybrid" || dense == "1";
  o.disable_dense_cpu = dense == "0";
  if (const std::string value = get("pinned_host_mb"); !value.empty()) {
    char* end = nullptr;
    const auto mb = std::strtoll(value.c_str(), &end, 10);
    if (end && *end == '\0' && mb >= 0) o.pinned_host_mb = mb;
  }
  return o;
}

}  // namespace flyx::exec
