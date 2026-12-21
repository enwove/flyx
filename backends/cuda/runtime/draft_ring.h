// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A sliding-window DFlash2 drafter's context K/V kept as a ring of slots (KvBuf::ring): how many slots it takes, and
// which positions the ring still holds for the drafter's window, so that a rewind, a restore or a snapshot never hands
// the drafter slots a later position overwrote.  Host only (tests/backends/cuda/draft_ring_test.cpp).
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>

#include "flyx/backend_abi.h"

namespace flyx::cuda {

// The ring's slots for a drafter attending its last `window` positions: the window, plus the rows a prefill pass
// writes at once (rows_cap) or the rounds a rewind reaches back across write past it (FLYX_ROUND_SLOTS rounds of a
// block's or a wide round's rows), in whole 64s.  0 (a slot a position) with the ring off, without a window, or where
// the ring would not be fewer slots than the cache's `cap` positions.  In 64 bits: a window may be INT_MAX.  The
// session reports the allocated count to the planner, which also uses it for the feature taps.
inline int dflash_ring_slots(bool on, int64_t window, int block, int rows_cap, int wide_rows, int cap) {
  if (!on || window <= 0 || window >= cap) return 0;
  const int64_t rollback = int64_t(FLYX_ROUND_SLOTS) * std::max({block, FLYX_MAX_ROWS, wide_rows});
  const int64_t ring = (window + std::max<int64_t>(rows_cap, rollback) + 63) / 64 * 64;
  return ring < cap ? int(ring) : 0;
}

// What a ring of `slots` slots still holds for a drafter that, at position X, reads the `reach` positions before X.
// Position p is in slot p % slots, so writing position q overwrites q - slots.  The floor: every position in
// [floor, X) is still there (X the sequence's position).  A checkpoint keeps the first position its window needs and
// whether that window is still there: a write since that reached into it (a later position in one of its slots, or a
// sequence that went back before it) takes it away.  Without a ring (slots 0) everything is held.
class DraftRing {
 public:
  void init(int slots, int reach) {
    slots_ = std::max(0, slots);
    reach_ = std::max(0, reach);
    floor_ = 0;
    replay_ = -1;
    for (Kept& k : kept_) k = {};
  }
  int slots() const { return slots_; }
  // Before wraparound even a short prefix still has its complete window. After it, every position
  // below this floor needs at least one key that writing through end overwrites (see wrote()).
  int checkpoint_floor(int end) const {
    return !slots_ || end <= slots_ ? 0 : end - slots_ + reach_;
  }
  // The first position the drafter at pos reads.
  int low(int pos) const { return std::max(0, pos - reach_); }
  // The drafter's window at pos (at most the sequence's position) is still in the ring.
  bool holds(int pos) const { return slots_ == 0 || low(pos) >= floor_; }
  // Positions [from, to) were written, or may have been (to: past the last row a pass may write, rejected rows and
  // a draft block's rows included).
  void wrote(int from, int to) {
    if (slots_ == 0 || to <= from) return;
    // Appending can overwrite the ring, but writing into the prefix changes the history itself.
    if (replay_ >= 0 && from < kept_[replay_].end) replay_ = -1;
    floor_ = std::max(floor_, to - slots_);
    for (Kept& k : kept_)
      if (k.ok && (from < k.end || to - slots_ > k.low)) k.ok = false;
    if (replay_ >= 0 && !copied_ && !kept_[replay_].ok) replay_ = -1;
  }
  // The sequence back at position 0: nothing before it to hold.  Checkpoints keep what they hold.
  void reset() { floor_ = 0; }
  // Checkpoint c taken at pos: its window, if the ring holds it now (else the checkpoint keeps none).
  bool keep(int c, int pos, bool replay = false) {
    if (c == replay_) replay_ = -1;
    if (slots_ && replay && holds(pos)) replay_ = c, copied_ = false;
    kept_[c] = {holds(pos), low(pos), pos};
    return kept_[c].ok;
  }
  // Checkpoint c's window is still in the ring: it may be restored or saved as a snapshot.
  bool kept(int c) const { return slots_ == 0 || kept_[c].ok; }
  // One host copy belongs to the latest replayable prompt end. Only a local restore can consume
  // it. A rewind has no checkpoint, and a snapshot reads the device window.  It is made once the ring is about to lose
  // that window: ahead of a launch that may write positions [from, to), whose rows follow it (else the prompt end's
  // history changes and the window is worth nothing).  The position it is due for, -1: none.
  int copy_due(int from, int64_t to) const {
    if (replay_ < 0 || copied_ || from < kept_[replay_].end || to - slots_ <= kept_[replay_].low) return -1;
    return kept_[replay_].end;
  }
  void copied() { copied_ = true; }
  bool has_replay(int c) const { return replay_ == c && copied_; }
  // Checkpoint c given up: no copy is made for it.
  void drop(int c) {
    if (c == replay_) replay_ = -1;
  }

  // The sequence restored to checkpoint c: the ring holds its window, nothing before it.
  void restored(int c) {
    if (slots_) floor_ = kept_[c].low;
  }
  // Every slot about to be replaced (a snapshot's load): no checkpoint's window survives, and nothing is held until
  // loaded() says what the slots hold.
  void replacing() {
    if (slots_ == 0) return;
    replay_ = -1;
    for (Kept& k : kept_) k.ok = false;
    floor_ = INT_MAX;
  }
  // The slots replaced by a snapshot of the state at pos: they hold its window (snapshots are saved only of
  // checkpoints whose window is kept).
  void loaded(int pos) {
    if (slots_) floor_ = low(pos);
  }

 private:
  struct Kept {
    bool ok = false;
    int low = 0, end = 0;
  };
  int slots_ = 0, reach_ = 0, floor_ = 0;
  int replay_ = -1;      // the checkpoint of the latest replayable prompt end
  bool copied_ = false;  // its window is in host memory
  Kept kept_[FLYX_CHECKPOINTS]{};
};

}  // namespace flyx::cuda
