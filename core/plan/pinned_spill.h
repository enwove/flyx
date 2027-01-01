// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which host copies of a decode layout leave pinned for pageable memory where the pinned limit does not hold them all:
// those whose pinned bytes save a round the least.
#pragma once

#include <cstdint>
#include <map>
#include <vector>

#include "core/plan/pinned_cap.h"

namespace flyx::plan {

// A host copy the GPU reads in place while it is pinned, and from a staging ring while it is pageable.
struct PinnedCopy {
  int id = -1;  // the caller's
  uint64_t bytes = 0;
  double saves_ms = 0.0;  // a round's, while it is pinned
  int arena = -1;         // the layer whose packed arena holds it; -1: an allocation of its own
  int tie = 0;            // the lower first, of copies that save the same a byte
};

struct PinnedRoom {
  PinnedCap cap;
  uint64_t taken = 0;  // what stays pinned beside the copies
  uint64_t granule = 2ull << 20;
  std::map<int, uint64_t> arena_bytes;  // each layer's whole packed arena
};

struct PinnedSpill {
  std::vector<int> ids;       // the copies that go to pageable memory
  uint64_t pinned_bytes = 0;  // what is pinned then, in whole granules
};

PinnedSpill spill_past(const PinnedRoom& room, const std::vector<PinnedCopy>& copies);

}  // namespace flyx::plan
