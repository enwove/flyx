// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

#include "core/interfaces/options.h"

namespace flyx::cuda {

// The estimate's min_runtime_bytes (interfaces::device_runtime_floor, which the model library's fit counts too).
inline uint64_t min_runtime(uint64_t weights) { return interfaces::device_runtime_floor(weights); }

// Test by subtraction so a huge checkpoint or requested context cannot wrap the requirement.
inline bool ple_fits_gpu(uint64_t free, uint64_t total, uint64_t weights, uint64_t kv_per_pos, uint64_t context) {
  if (!total) return false;
  for (uint64_t held : {weights, std::max<uint64_t>(384ull << 20, total / 40), min_runtime(weights)}) {
    if (held > free) return false;
    free -= held;
  }
  return !kv_per_pos || context <= free / kv_per_pos;
}

// The page-locked memory a whole PLE table on the host may be pinned in: the pinned budget (query_pinned_budget, what
// is left of it now; UINT64_MAX: none) with `released` back (pins the open gives up first: the models it replaces',
// or none) less `owed`, the pinned memory the load's offload plan has not taken yet.  The plan fits its expert pages
// to the same budget (plan_offload) and the driver refuses one past it, so the table gets only what they leave: they
// are read every round, the table a few rows a token, which its file serves as well.
inline uint64_t ple_pinned_room(uint64_t budget, uint64_t released, uint64_t owed) {
  if (budget == UINT64_MAX) return budget;
  const uint64_t room = budget + std::min(released, UINT64_MAX - 1 - budget);
  return room - std::min(room, owed);
}

}  // namespace flyx::cuda
