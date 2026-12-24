// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <mutex>
#include <set>

namespace flyx::cuda {

// New sequences need room for the widest live permanent plan. A retained shared allocation can be wider.
inline int sequence_prefill_width(const std::multiset<int>& live_rows, int allocated_rows) {
  return live_rows.empty() ? allocated_rows : *live_rows.rbegin();
}

template <typename Mutex, typename Seq, typename Build>
void build_sequence(Mutex& prefill_mu, Seq& probe, Seq& seq, Build build) {
  // Keep the geometry the dry run priced until the live pool holds and maps its shared slab pages.
  std::lock_guard lock(prefill_mu);
  build(probe);
  seq.own.gather_rows = probe.own.gather_rows;
  seq.own.pass_ring_bytes = probe.own.pass_ring_bytes;
  seq.own.bound_pass_rows = probe.own.bound_pass_rows;
  seq.arena_dev_bytes = probe.arena_dev_bytes;
  seq.arena_host_bytes = probe.arena_host_bytes;
  build(seq);
}

}  // namespace flyx::cuda
