// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Caches whose rows read their last `window` positions kept as a ring of slots, of which every checkpoint copies that
// window (and the ring's sink) to host memory (KvBuf::swa_ring: the target's and DSpark's sliding-window layers, and
// past 8 of option mtp_window's windows DSpark's Full layer and the MTP layer): how many slots they take, from which
// position on they still hold the window a row reads, which positions and slots a checkpoint's copy holds, and how
// many rows later that copy may be made, and the page-locked blocks it goes to; and the pass ring a pass wider than a sliding-window layer's ring takes past
// its window writes and reads that layer's cache through.  Host only (tests/backends/cuda/window_ring_test.cpp).
#pragma once

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "core/interfaces/op_sizing.h"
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
// [p - window, p - 1] and writes p - 1): the same floor.  Until the ring has gone round (ring_hi at most its slots)
// every position is still in a slot of its own.
inline int64_t window_ring_floor(int64_t ring_hi, int ring, int sink, int64_t window) {
  return ring_hi <= ring ? 0 : ring_hi - (ring - sink) + window - 1;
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
// How many of the `left` page-locked blocks that such a copy, and those due before it, still need are made beside a
// round, where a round keeps `kept` rows and `rows_left` more may be written before the copy is due: the round's share
// of them, so none until it takes one a round to have them all by then, for the reply may end before.
inline int late_blocks_due(int left, double kept, int64_t rows_left) {
  return double(rows_left) <= kept ? left : int(left * kept / double(rows_left));
}
// The positions a checkpoint slot's page-locked block is made for, for a checkpoint at `pos`, where the block holds
// `least` bytes at no position and `whole` (no less) at every one: every position (INT_MAX) where the windows add no
// more than an eighth to what it holds at any (the recurrent states), so that the block a sequence pins before its
// first prompt (seq_commit) serves a prompt of any length; else pos to a power of two, at least 256, so that a short
// conversation pins what it holds, not every layer's window.
inline int checkpoint_block_positions(int pos, size_t least, size_t whole) {
  constexpr unsigned kLeastPositions = 256;
  if (whole - least <= least / 8) return INT_MAX;
  return int(std::min(std::bit_ceil(std::max(unsigned(pos), kLeastPositions)), 1u << 30));
}
// How a checkpoint slot comes by a page-locked block with room for a checkpoint at `pos` (flyx_seq::ckp_spare): the
// narrowest of the sequence's spare blocks of its kind with room (`spares`: the furthest checkpoint each has room for);
// else a new one of `bytes`, where the blocks pinned stay within `most`; else, where the caller waits for the device
// anyway, a new one once the spares (`spare_bytes`, all kinds), and then the slot's own narrower block (`own` bytes),
// are unpinned, for unpinning waits for every stream's work; else none now.
struct BlockPick {
  int spare = -1;                                // the spare taken
  bool pin = false;                              // a new one
  bool unpin_spares = false, unpin_own = false;  // before it
};
inline BlockPick pick_checkpoint_block(std::span<const int> spares, int pos, size_t bytes, size_t pinned,
                                       size_t spare_bytes, size_t own, size_t most, bool may_wait) {
  BlockPick pick;
  for (size_t i = 0; i < spares.size(); ++i)
    if (spares[i] >= pos && (pick.spare < 0 || spares[i] < spares[size_t(pick.spare)])) pick.spare = int(i);
  if (pick.spare >= 0) return pick;
  if (pinned + bytes <= most || !may_wait) {
    pick.pin = pinned + bytes <= most;
    return pick;
  }
  pick.unpin_spares = spare_bytes > 0;
  pinned -= std::min(pinned, spare_bytes);
  pick.unpin_own = pinned + bytes > most && own > 0;
  if (pick.unpin_own) pinned -= std::min(pinned, own);
  pick.pin = pinned + bytes <= most;
  return pick;
}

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

// ---- passes wider than a sliding-window layer's ring room: the plan's pass ring -------------------------------------
// A pass of more rows than a sliding-window cache's ring takes past its window (window_ring_room) writes and reads the
// cache through a pass ring (op_sizing::window_pass_ring_slots: the window and the pass's rows) in its plan's prefill
// buffers, the session's ring keeping its size.  Before the pass's attention prep: the slots of the positions the pass
// neither copies in nor writes are zeroed (what an attention tile reads past the window is then finite, as the
// session's ring's always is), and the window before the pass is copied in.  The pass's rows are written and attended
// there, by the kernels and to the keys a ring holding them all gives (the attention reads a position's slot in
// whichever ring, and a key past the window adds nothing: the same bits).  After it: the rows the session's ring keeps
// of them are copied back, which leaves that ring as passes of its room would have.  The session's ring takes only
// positions of the pass's own rows, as a pass written straight into it does: the launch's late_before (checkpoints.cpp,
// for the pass's rows) has already made the copies of checkpoints whose window those rows reach (flyx_seq::ckp_late).
// Rings hold position p at p % slots (KvRef::slot_of without a sink, which a pass ring's cache has none of).
struct WindowPassCopies {
  int64_t clear_first = 0, clear_count = 0;  // positions whose pass-ring slots are zeroed
  int64_t in_first = 0, in_count = 0;        // from the session's ring into the pass ring
  int64_t back_first = 0, back_count = 0;    // from the pass ring back into the session's ring
};
// A pass of `rows` rows from `pos` on a layer whose rows read their last `window` positions (the row at p reads
// [p - window + 1, p]), its session's ring `ring` slots and its pass ring `pass_ring` (window_pass_ring_slots).
inline WindowPassCopies window_pass_copies(int64_t pos, int64_t rows, int64_t window, int64_t ring, int64_t pass_ring) {
  WindowPassCopies c;
  c.in_first = std::max<int64_t>(0, pos - window + 1);
  c.in_count = pos - c.in_first;
  c.clear_first = pos + rows;
  c.clear_count = std::max<int64_t>(0, pass_ring - c.in_count - rows);
  c.back_count = std::min(rows, ring);
  c.back_first = pos + rows - c.back_count;
  return c;
}

// Positions [first, first + count) in runs that stay within whole slots of two rings (`a` and `b` slots; 0: a slot a
// position, no wrap): one copy a run, cut where either ring wraps.
struct PassRingRun {
  int64_t first = 0, count = 0;
};
inline std::vector<PassRingRun> pass_ring_runs(int64_t first, int64_t count, int64_t a, int64_t b) {
  std::vector<PassRingRun> out;
  for (int64_t p = first, end = first + count; p < end;) {
    int64_t take = end - p;
    if (a > 0) take = std::min(take, a - p % a);
    if (b > 0) take = std::min(take, b - p % b);
    out.push_back({p, take});
    p += take;
  }
  return out;
}

// The most rows a pass run as one writes into a sliding-window cache's ring of `ring` slots (seq_limits' max_rows of
// it): rows_cap, or what the ring holds past its window where that is more; no bound of the ring's where a pass ring
// takes the cache's wider passes.
inline int64_t window_ring_pass_rows(int ring, int sink, int64_t window, int rows_cap, bool pass_ring) {
  if (pass_ring) return INT64_MAX;
  return std::max(rows_cap, window_ring_room(ring, sink, window));
}

// A sliding-window cache a pass ring takes (runtime/state.cpp window_pass_ring_caches): its index in the state table,
// the widest window its attention blocks read, its K/V heads and head dim, and whether a later block of the pass reads
// what it wrote there (kv_shared: Gemma 4's E2B / E4B), which keeps that pass ring its own through the pass; the
// other caches take turns in one, a layer at a time.
struct PassRingCache {
  int kv = -1;
  int64_t window = 0;
  int nkv = 0, hd = 0;
  bool fp8 = false, read_later = false;
};
struct PassRingPlace {
  int64_t slots = 0;  // 0: no pass ring
  uint64_t at = 0;    // from the pass rings' start
  flyx::interfaces::op_sizing::WindowPassRingPlanes planes;
};
// The pass rings for passes of `rows` rows at once (a layer-major pass's sub-passes): the shared one first, as large
// as the largest of its caches', then each read_later cache's own in the table's order.  place[kv] for each of the
// table's n_kv caches.
struct PassRingLayout {
  std::vector<PassRingPlace> place;
  uint64_t bytes = 0;
};
inline PassRingLayout pass_ring_layout(const std::vector<PassRingCache>& caches, int n_kv, int64_t rows) {
  namespace sz = flyx::interfaces::op_sizing;
  PassRingLayout out;
  out.place.assign(size_t(std::max(n_kv, 0)), PassRingPlace{});
  if (rows <= 0) return out;
  for (const PassRingCache& c : caches) {
    if (c.kv < 0 || c.kv >= n_kv) continue;
    PassRingPlace& p = out.place[size_t(c.kv)];
    p.slots = sz::window_pass_ring_slots(c.window, rows);
    p.planes = sz::window_pass_ring_planes(p.slots, c.nkv, c.hd, c.fp8);
    if (!c.read_later) out.bytes = std::max(out.bytes, p.planes.bytes);
  }
  for (const PassRingCache& c : caches) {
    if (c.kv < 0 || c.kv >= n_kv || !c.read_later) continue;
    PassRingPlace& p = out.place[size_t(c.kv)];
    p.at = out.bytes;
    out.bytes += p.planes.bytes;
  }
  return out;
}

}  // namespace flyx::cuda
