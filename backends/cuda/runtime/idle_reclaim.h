// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Giving a device pool's idle pages back to the driver only where an allocation outside the pool needs their room.
#pragma once

#include <algorithm>
#include <cstddef>

namespace flyx::cuda {

// The idle pool bytes to give back so an allocation of `need` bytes fits beside `spare` (what the allocator lets one
// allocation take now: device_spare). 0 where it fits already (no pressure: the pool stays warm), where the pool has
// nothing idle, or where even every idle byte would not make it fit (giving them back would only lose warm pages
// before the same refusal). Otherwise the shortfall rounded up to whole granules, at most `idle`.
inline size_t idle_reclaim_bytes(size_t need, size_t spare, size_t idle, size_t granule) {
  if (need <= spare || idle == 0) return 0;
  const size_t shortfall = need - spare;
  if (shortfall > idle) return 0;
  const size_t whole = granule ? shortfall / granule * granule : shortfall;
  const size_t rounded = whole < shortfall ? whole + granule : whole;
  return std::min(idle, rounded);
}

// Releases from `pool` (PagePool's free_bytes / granule / trim) the idle pages an allocation of `need` lacks room for,
// and returns the bytes released. `spare()` (a live device query) runs only when the pool has idle pages, so a call
// with nothing to reclaim costs no query; the pool's lent pages and the idle pages the allocation does not need stay.
template <class Pool, class Spare>
size_t reclaim_idle_for(Pool& pool, size_t need, Spare&& spare) {
  if (need == 0) return 0;
  const size_t idle = pool.free_bytes();
  if (idle == 0) return 0;
  const size_t give = idle_reclaim_bytes(need, spare(), idle, pool.granule());
  if (give == 0) return 0;
  pool.trim(idle - give);
  return give;
}

}  // namespace flyx::cuda
