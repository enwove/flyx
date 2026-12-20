// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a round's attention reads of a cache with a low-bit copy, from a sequence's facts alone (plain C++, no CUDA), so
// a host test states the rule (tests/backends/cuda/runtime/strata_phase_test.cpp).  flyx_seq::strata_phase
// (runner.cpp) gathers the facts for every round, wide pass and batch that asks.
#pragma once

#include "flyx/backend_abi.h"

namespace flyx::cuda {

// The cache (every position), the copy (strata attention), or both, the copy's output replacing the rows at the
// switch or past it.
enum StrataPhase { kStrataNone, kStrataAll, kStrataBoth };

struct StrataPhaseFacts {
  int kv_method = FLYX_KV_READ_ALL;  // the sequence's own (take_method): FLYX_KV_STRATA where it reads a copy at all
  int strata_from = 0;               // its switch (take_method), read for a copy kept by the sequence itself
  bool paged_copy = false;           // a cache's copy is a paged object (KvBuf::paged_draft_id)
  bool paged_copy_bound = false;     // and the plan bound one (KvBuf::kq)
  int option_from = -1;              // the user's strata_from option (BackendOptions kernels.strata_from), -1 unset
  bool pageable_layers = false;      // caches in pageable host memory (flyx_seq::page_layers)
  long long first = 0;               // the position of the round's first row (the host's last read position)
  long long last = 0;                // its last row's, past the rounds in flight
};

// Whether a sequence ever reads the copy is its own method's to say: FLYX_KV_AUTO's switch is a position the open
// locked for every session (take_method), at or past the context where nothing sets one, never where a plan placed
// the K/V.  A plan that binds a paged copy (the planner's indexed candidate, which an exact plan that no longer fits
// VRAM, a drafter's bytes among it, can tip into) changes no row's attention of a sequence that reads every position
// exactly: speculation never changes output (Gate 4).  A sequence that reads the copy reads a paged one the plan bound
// whole, or from the user's switch where its caches are on the device; one it keeps itself from its own switch.
inline StrataPhase strata_phase_of(const StrataPhaseFacts& f) {
  if (f.kv_method != FLYX_KV_STRATA) return kStrataNone;
  long long from = f.strata_from;
  if (f.paged_copy) {
    if (!f.paged_copy_bound) return kStrataNone;
    if (f.option_from <= 0 || f.pageable_layers) return kStrataAll;
    from = f.option_from;
  }
  if (f.first >= from) return kStrataAll;
  return f.last < from ? kStrataNone : kStrataBoth;
}

}  // namespace flyx::cuda
