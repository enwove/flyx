// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Caches whose rows read their last `window` positions kept as a ring of slots that every checkpoint copies to host
// memory (KvBuf::swa_ring: the target's and DSpark's sliding-window layers, and past 8 of option mtp_window's windows
// DSpark's Full layer and the MTP layer): how many slots they take, and from which position on they still hold the
// window a row reads.  The slots are op_sizing's (core/interfaces/op_sizing.h), the one count the model tree's
// manifests state too.  Host only (tests/backends/cuda/window_ring_test.cpp).
#pragma once

#include <cstdint>

#include "core/interfaces/op_sizing.h"

namespace flyx::cuda {

// The ring's slots: its first `sink` positions kept for good (KvRef::slot_of), then the window plus the rows one
// prefill pass writes at once (rows_cap: a checkpoint inside the pass, prefill_snapshot's, then still finds its
// window) or the rows of the rounds a rewind reaches back across (FLYX_ROUND_SLOTS rounds and a wide round's), in
// whole 64s.  0 (a slot a position) without a window or where the ring would not be fewer slots than the cache's
// `cap` positions.  In 64 bits: a window may be INT_MAX.  The rings an option's window gives (the MTP layer's, DSpark's
// Full layer's at long contexts) take this one.
inline int window_ring_slots(int64_t window, int64_t sink, int rows_cap, int wide_rows, int cap) {
  return int(::flyx::interfaces::op_sizing::window_ring_slots(window, sink, rows_cap, wide_rows, cap));
}

// A cache's own window's ring (a sliding-window layer's, the target's or a drafter's): window_ring_slots of rows_cap,
// widened for a pass wider than rows_cap where its binary16 rows and the context allow
// (op_sizing::window_cache_ring_slots).  An attention block's ring past its window and sink then bounds the
// session's seq_limits max_rows at that wider pass, not at rows_cap.
inline int window_cache_ring_slots(int64_t window, int64_t sink, int rows_cap, int wide_rows, int cap, int n_kv,
                                   int head_dim) {
  return int(
      ::flyx::interfaces::op_sizing::window_cache_ring_slots(window, sink, rows_cap, wide_rows, cap, n_kv, head_dim));
}

// The first position whose window the ring holds, positions before `ring_hi` the last written (and past the sink, of
// those the ring - sink latest): the row there reads [pos - window + 1, pos], its own written by its round.  The MTP
// layer keeps its entries a position behind (a pass from p writes entries p - 1 on; its draft step at p reads
// [p - window, p - 1] and writes p - 1): the same floor.
inline int64_t window_ring_floor(int64_t ring_hi, int ring, int sink, int64_t window) {
  return ring_hi - (ring - sink) + window - 1;
}

}  // namespace flyx::cuda
