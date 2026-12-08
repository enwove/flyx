// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Caches whose rows read their last `window` positions kept as a ring of slots, of which every checkpoint copies that
// window (and the ring's sink) to host memory (KvBuf::swa_ring: the target's and DSpark's sliding-window layers, and
// past 8 of option mtp_window's windows DSpark's Full layer and the MTP layer): how many slots they take, from which
// position on they still hold the window a row reads, which positions and slots a checkpoint's copy holds, and how
// many rows later that copy may be made.  Host only (tests/backends/cuda/window_ring_test.cpp).
#pragma once

#include <algorithm>
#include <cstdint>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

// The ring's slots: its first `sink` positions kept for good (KvRef::slot_of), then the window plus the rows one
// prefill pass writes at once (rows_cap: a checkpoint inside the pass, prefill_snapshot's, then still finds its
// window) or the rows of the rounds a rewind reaches back across (FLYX_ROUND_SLOTS rounds and a wide round's), in
// whole 64s.  0 (a slot a position) without a window or where the ring would not be fewer slots than the cache's
// `cap` positions.  In 64 bits: a window may be INT_MAX.
inline int window_ring_slots(int64_t window, int64_t sink, int rows_cap, int wide_rows, int cap) {
  if (window <= 0 || cap <= 0) return 0;
  const int64_t span = std::max<int64_t>(int64_t(FLYX_ROUND_SLOTS) * FLYX_MAX_ROWS + wide_rows, rows_cap);
  const int64_t ring = (std::max<int64_t>(sink, 0) + window + span + 63) / 64 * 64;
  return ring < cap ? int(ring) : 0;
}

// The first position whose window the ring holds, positions before `ring_hi` the last written (and past the sink, of
// those the ring - sink latest): the row there reads [pos - window + 1, pos], its own written by its round.  The MTP
// layer keeps its entries a position behind (a pass from p writes entries p - 1 on; its draft step at p reads
// [p - window, p - 1] and writes p - 1): the same floor.
inline int64_t window_ring_floor(int64_t ring_hi, int ring, int sink, int64_t window) {
  return ring_hi - (ring - sink) + window - 1;
}

// What a checkpoint at `pos` keeps of a ring, by position: the sink's positions [0, sink_n), then the `window` before
// pos, [lo, lo + n).  The rows from pos on read no other (window_ring_floor: a sliding-window layer's row at p reads
// [p - window + 1, p]; the MTP layer's draft step at p its sink and [p - window, p - 1]), a restore clears the rounds
// a rewind could go back to, and a checkpoint inside a pass (prefill_snapshot's) still finds these in the ring
// (flyx_seq::ring_snap_cap), while the slots before them the pass's end may have overwritten.
struct WindowKeep {
  int sink_n = 0, lo = 0, n = 0;
  int rows() const { return sink_n + n; }
};
inline WindowKeep window_ring_keep(int pos, int sink, int64_t window) {
  WindowKeep k;
  k.sink_n = std::clamp(pos, 0, std::max(sink, 0));
  k.lo = int(std::max<int64_t>(std::max(sink, 0), pos - window));
  k.n = std::max(0, pos - k.lo);
  return k;
}
// The most rows a checkpoint keeps of a ring: what its slot in host memory holds of the cache.
inline int window_ring_keep_rows(int ring, int sink, int64_t window) {
  return int(std::min<int64_t>(ring, std::max(sink, 0) + window));
}

// The rows written from a checkpoint's position on that leave what it keeps of a ring in the ring's slots: the row at
// pos + room is the first to take the slot of the window's first position, pos - window (KvRef::slot_of).  A copy
// made before a launch reaches that row holds what one made at the checkpoint holds (flyx_seq::ckp_late).
inline int window_ring_room(int ring, int sink, int64_t window) {
  return int(std::max<int64_t>(0, ring - std::max(sink, 0) - window));
}
// Whether rings of that room still hold what a checkpoint at `pos` keeps of them once the rows up to `end` (one past
// the last) are written.
inline bool window_ring_keeps(int64_t pos, int room, int64_t end) { return end <= pos + room; }

// The slots of a ring that hold positions [lo, lo + n) past its sink (KvRef::slot_of), n no more than the ring's
// slots past the sink: one run of slots, or two where the positions wrap.
struct RingRuns {
  int slot[2] = {0, 0}, n[2] = {0, 0};
};
inline RingRuns window_ring_runs(int lo, int n, int ring, int sink) {
  RingRuns r;
  const int span = ring - sink;
  if (n <= 0 || span <= 0) return r;
  const int off = (lo - sink) % span;
  r.slot[0] = sink + off;
  r.n[0] = std::min(n, span - off);
  r.slot[1] = sink;
  r.n[1] = n - r.n[0];
  return r;
}

}  // namespace flyx::cuda
