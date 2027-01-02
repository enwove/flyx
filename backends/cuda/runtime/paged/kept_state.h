// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which sequences' state on the paged K/V and recurrent-state objects a plan's publish keeps (layouts.cpp
// enter_plan's keep_state).  Plain C++: tested without a GPU
// (tests/backends/cuda/runtime/paged/kept_state_test.cpp).
#pragma once

#include <cstdint>

namespace flyx::cuda::paged {

// The live sequences whose objects a plan of session `session_id` moves: that session's, and every one that ran on the
// direct K/V holds (`direct`: PagedRuntime::uses_direct_holds), whatever its session.  True where one of them has state
// worth keeping, after `quiesce` ran on each that has: the publish copies the kept state out on a stream of its own,
// which waits for no work of the sequence, so a round still in flight would be copied half written.
// It asks `Seq::kept_state`, not the position: read_result moves the position on without residency_mu, and a round
// launched from position 0, or one in flight, has already written rows the position does not show yet.  The caller
// holds residency_mu exclusive, so none of a sequence's calls that write the objects (prefill, launch, rewind, restore,
// snapshot_load) runs beside it, and the live list's mutex.
template <class Seqs, class Direct, class Quiesce>
bool publish_keeps_state(const Seqs& live, uint64_t session_id, Direct&& direct, Quiesce&& quiesce) {
  bool keep = false;
  for (const auto* seq : live) {
    if (!seq || !seq->kept_state) continue;
    if (seq->session_id != session_id && !direct(*seq)) continue;
    quiesce(*seq);
    keep = true;
  }
  return keep;
}

}  // namespace flyx::cuda::paged
