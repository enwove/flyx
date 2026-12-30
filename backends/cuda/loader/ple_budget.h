// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>

namespace flyx::cuda {

// The page-locked memory a whole PLE table on the host may be pinned in: the pinned budget (query_pinned_budget, what
// is left of it now; UINT64_MAX: none) with `released` back (pins the open gives up first: the models it replaces',
// or none) less `owed`, the pinned memory the load's plan has not taken yet.  The plan fits its expert pages
// to the same budget and the driver refuses one past it, so the table gets only what they leave: they
// are read every round, the table a few rows a token, which its file serves as well.
inline uint64_t ple_pinned_room(uint64_t budget, uint64_t released, uint64_t owed) {
  if (budget == UINT64_MAX) return budget;
  const uint64_t room = budget + std::min(released, UINT64_MAX - 1 - budget);
  return room - std::min(room, owed);
}

}  // namespace flyx::cuda
