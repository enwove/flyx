// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Page-locked host memory refused (OutOfHostMemory, where the driver or the pinned cap says no): one more try after
// freeing some, then a fallback the caller picks, most often the same bytes in pageable memory.  The phase switch and
// the weight binding take every pinned host backing through these, so the order (try, reclaim, try, fall back) and
// what a fallback clears and records are written once.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "backends/cuda/errors.h"
#include "backends/cuda/runtime/paged/object_table.h"
#include "backends/cuda/runtime/paged/paged_runtime.h"

namespace flyx::cuda::paged {

// attempt(); where it is refused page-locked memory, reclaim() frees what it may (false: it may not, and that refusal
// is thrown) and attempt() runs once more, a second refusal thrown too.
template <class Attempt, class Reclaim>
void retry_after_reclaim(Attempt&& attempt, Reclaim&& reclaim) {
  try {
    attempt();
    return;
  } catch (const OutOfHostMemory&) {
    if (!reclaim()) throw;
  }
  attempt();
}

// As retry_after_reclaim, but a second refusal is the caller's to fall back from: false, its sticky CUDA error
// cleared.
template <class Attempt, class Reclaim>
bool pinned_after_reclaim(Attempt&& attempt, Reclaim&& reclaim) {
  try {
    attempt();
    return true;
  } catch (const OutOfHostMemory&) {
    if (!reclaim()) throw;
  }
  try {
    attempt();
    return true;
  } catch (const OutOfHostMemory&) {
    (void)cudaGetLastError();
    return false;
  }
}

// Where a host backing's pinned request spills to: pageable memory, the object's whole backing moved there with it (a
// backing has one tier).
struct PinnedSpill {
  ObjectTable& table;
  VmmStats* stats = nullptr;         // the backing's own calls
  VmmStats* retier_stats = nullptr;  // the move of a backing already there to pageable memory
  PagedRuntime* oom = nullptr;       // records the spill (note_pinned_oom); null: not recorded
};

// [lo, lo + len) of object tid backed in `tier`: a pinned request refused twice (pinned_after_reclaim) spills.
// Returns the tier the range was backed in.
template <class Reclaim>
HostTier ensure_backing_or_spill(const PinnedSpill& p, int tid, size_t lo, size_t len, HostTier tier,
                                 Reclaim&& reclaim) {
  auto ensure = [&](HostTier t) { p.table.ensure_host_backing_range(tid, lo, len, t, p.stats); };
  if (tier != HostTier::pinned) {
    ensure(tier);
    return tier;
  }
  if (pinned_after_reclaim([&] { ensure(HostTier::pinned); }, reclaim)) return HostTier::pinned;
  if (p.oom) p.oom->note_pinned_oom();
  const ObjectRecord& rec = p.table.get(tid);
  if (rec.has_host_backing() && rec.host_tier != HostTier::pageable)
    p.table.retier_host_backing(tid, HostTier::pageable, p.retier_stats);
  ensure(HostTier::pageable);
  return HostTier::pageable;
}

// Object tid's existing backing moved to `tier` by the same rule: refused twice, it moves to pageable memory instead.
// Returns the tier it is in.
template <class Reclaim>
HostTier retier_or_spill(const PinnedSpill& p, int tid, HostTier tier, Reclaim&& reclaim) {
  auto retier = [&](HostTier t) { p.table.retier_host_backing(tid, t, p.retier_stats); };
  if (tier != HostTier::pinned) {
    retier(tier);
    return tier;
  }
  if (pinned_after_reclaim([&] { retier(HostTier::pinned); }, reclaim)) return HostTier::pinned;
  if (p.oom) p.oom->note_pinned_oom();
  if (p.table.get(tid).host_tier != HostTier::pageable) retier(HostTier::pageable);
  return HostTier::pageable;
}

}  // namespace flyx::cuda::paged
