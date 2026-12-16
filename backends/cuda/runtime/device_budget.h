// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Device bytes in the active plan's scope. The physical pool also serves unrelated session loans.
#pragma once

#include "backends/cuda/errors.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace flyx::cuda {

struct DeviceBudget {
  size_t limit = 0;
  size_t required_arena = 0;
  size_t outside_arena = 0;

  bool fits() const { return outside_arena <= limit && required_arena <= limit - outside_arena; }

  // Only the residual whole pages can retain other-phase mappings or stay warm.
  size_t optional(size_t mapped, size_t granule) const {
    if (outside_arena >= limit || mapped >= limit - outside_arena) return 0;
    const size_t spare = limit - outside_arena - mapped;
    return spare - spare % granule;
  }

  size_t arena_target(size_t desired, size_t granule) const {
    return std::clamp(desired, required_arena, required_arena + optional(required_arena, granule));
  }

  // Active loans already include the arena, and may include more than the estimated peak.
  // Pages for a later step of this pass are mandatory even though currently idle.
  size_t idle_target(size_t active, size_t mapped, size_t idle, size_t granule, bool warm) const {
    const size_t peak = outside_arena + mapped;
    const size_t required = peak > active ? peak - active : 0;
    if (!warm || idle <= required) return required;
    const size_t extra = std::max(active, peak) - outside_arena;
    return required + std::min(idle - required, optional(extra, granule));
  }
};

// Zero in the ABI means unspecified. A live backend quote of zero means there is no room.
inline size_t active_device_limit(size_t pool, size_t live, size_t plan) {
  return std::min(std::min(pool, live), plan ? plan : std::numeric_limits<size_t>::max());
}

// The idle pool bytes to give back so an allocation of `need` bytes fits beside `spare` (what the allocator lets one
// allocation take now: device_spare). 0 where it fits already (no pressure: the pool stays warm), where the pool has
// nothing idle, or where even every idle byte would not make it fit (giving them back would only lose warm pages
// before the same refusal). Otherwise the shortfall rounded up to whole granules, at most `idle`.
inline size_t idle_reclaim_bytes(size_t need, size_t spare, size_t idle, size_t granule) {
  if (need <= spare || idle == 0) return 0;
  const size_t shortfall = need - spare;
  if (shortfall > idle) return 0;
  const size_t whole = granule ? shortfall / granule * granule : shortfall;
  return whole == shortfall ? whole : whole + std::min(granule, idle - whole);
}

// Releases from `pool` (PagePool's free_bytes / granule / trim) the idle pages an allocation of `need` lacks room for,
// and returns the bytes released. Reserve the subsequent pool draws before giving the driver any idle pages.
template <class Pool, class Spare>
size_t reclaim_idle_for(Pool& pool, size_t need, Spare&& spare, size_t pooled = 0) {
  const size_t idle = pool.free_bytes();
  if (!pooled && (!need || !idle)) return 0;
  const size_t free = spare();
  const size_t give = idle_reclaim_bytes(need, free, idle, pool.granule());
  if (pooled) {
    const size_t left = idle - give;
    const size_t growth = pooled - std::min(pooled, left);
    if ((need > free && !give) || growth > free - std::min(free, need))
      throw OutOfDeviceMemory("out of memory: session arena and deferred device buffers exceed shared headroom");
  }
  if (give == 0) return 0;
  pool.trim(idle - give);
  // The driver checks the actual arena again on allocation. Neither the estimate nor a failed trim is a credit.
  return idle - std::min(idle, pool.free_bytes());
}

}  // namespace flyx::cuda
