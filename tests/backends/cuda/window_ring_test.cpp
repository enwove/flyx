// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Caches kept as a ring of slots whose sink and window every checkpoint copies to host memory
// (backends/cuda/runtime/window_ring.h): their slots at the cache's edges and for the windows options may give, and,
// on a model of the device's ring (KvRef::slot_of: a sink kept for good, the other positions in turn), what they hold
// through prefill passes, rounds, checkpoints, restores and rewinds as runtime/runner.cpp drives them, and what a
// checkpoint's copy holds: the sink's positions and the window before its position, restored into the ring it came
// from or loaded into one of other slots, and made at the checkpoint or as many rows later as the ring keeps it.  The
// MTP layer's entries (a position behind the sequence's) as a sliding-window layer's rows.  The pass ring a pass wider
// than a sliding-window layer's ring room writes and reads through: its slots for any window and pass, its copies'
// runs, the plan's layout of them, and on the ring model that every row of a wide pass finds its window there and the
// session's ring ends as narrow passes leave it, with the session's ring no larger.  The page-locked blocks the copies
// go to: when they are made beside rounds, which one a checkpoint slot takes, and for how many positions.
#include "backends/cuda/runtime/window_ring.h"
#include "backends/cuda/runtime/checked_size.h"
#include "tests/common/check.h"

#include <algorithm>
#include <climits>
#include <string>
#include <vector>

namespace {

using flyx::cuda::BlockPick;
using flyx::cuda::checkpoint_block_positions;
using flyx::cuda::late_blocks_due;
using flyx::cuda::pick_checkpoint_block;
using flyx::cuda::pass_ring_layout;
using flyx::cuda::pass_ring_runs;
using flyx::cuda::PassRingCache;
using flyx::cuda::RingRuns;
using flyx::cuda::window_pass_copies;
using flyx::cuda::window_ring_floor;
using flyx::cuda::window_ring_keep;
using flyx::cuda::window_ring_keep_rows;
using flyx::cuda::window_ring_keeps;
using flyx::cuda::window_ring_pass_rows;
using flyx::cuda::window_ring_room;
using flyx::cuda::window_ring_runs;
using flyx::cuda::window_ring_slots;
using flyx::cuda::WindowKeep;
namespace sz = flyx::interfaces::op_sizing;

// What a ring of `ring` slots holds, slot by slot, as the device writes it: positions [0, sink) in their own slots,
// the others in turn in the rest.
struct Ring {
  int ring = 0, sink = 0;
  std::vector<int> held;  // the position in each slot (-1: none yet)
  Ring(int r, int s) : ring(r), sink(s), held(size_t(r), -1) {}
  int slot(int p) const { return p < sink ? p : sink + (p - sink) % (ring - sink); }
  void write(int from, int to) {
    for (int p = std::max(0, from); p < to; ++p) held[size_t(slot(p))] = p;
  }
  bool has(int from, int to) const {
    for (int p = std::max(0, from); p < to; ++p)
      if (held[size_t(slot(p))] != p) return false;
    return true;
  }
  // A checkpoint's copy at pos (copy_checkpoint_state): what the slots of the sink's positions and of the `window`
  // before pos hold, in the order of those positions (window_ring_keep, window_ring_runs).  A restore, or a
  // snapshot's load into a ring of other slots, puts them where this ring keeps those positions.
  struct Copy {
    int pos = 0, window = 0;
    std::vector<int> held;
  };
  Copy copy(int pos, int window) const {
    Copy c{pos, window, {}};
    const WindowKeep keep = window_ring_keep(pos, sink, window);
    c.held.assign(held.begin(), held.begin() + keep.sink_n);
    const RingRuns runs = window_ring_runs(keep.lo, keep.n, ring, sink);
    for (int j = 0; j < 2; ++j)
      c.held.insert(c.held.end(), held.begin() + runs.slot[j], held.begin() + runs.slot[j] + runs.n[j]);
    return c;
  }
  void restore(const Copy& c) {
    const WindowKeep keep = window_ring_keep(c.pos, sink, c.window);
    std::copy(c.held.begin(), c.held.begin() + keep.sink_n, held.begin());
    const RingRuns runs = window_ring_runs(keep.lo, keep.n, ring, sink);
    auto from = c.held.begin() + keep.sink_n;
    for (int j = 0; j < 2; ++j) {
      std::copy(from, from + runs.n[j], held.begin() + runs.slot[j]);
      from += runs.n[j];
    }
  }
};

// A layer the ring holds, from the sequence's side.  A sliding-window layer's row at p reads [p - window + 1, p], a
// pass from p writing p on.  The MTP layer keeps (hidden at j, token j + 1) as entry j: a pass from p writes entries
// p - 1 on, and its first draft step at p reads its sink and [p - window, p - 1], writing entry p - 1 itself
// (regions/drafters.cpp: mtp_context, mtp_draft_attention through kv_window).  `lag`: 1 for the MTP layer's.
struct Layer {
  int window = 0, sink = 0, lag = 0;
  // A pass of n rows from p, or a round of n rows from p (its rejected rows and the MTP layer's draft steps inside).
  void wrote(Ring& r, int p, int n) const { r.write(p - lag, p + n - lag); }
  // The row at p (the MTP layer's: its first draft step) finds what it reads from before it in the ring: its own entry
  // it writes.
  bool reads(const Ring& r, int p) const {
    const int q = p - lag, first = std::max(0, q - window + 1);
    const int head = first > sink ? sink : 0, from = first > sink ? first : 0;
    return r.has(0, head) && r.has(from, q);
  }
};

// gguf_test's sizes and the defaults: mtp_window 4096 beside prefill passes of 4096 rows (16 GB free) or 1024.
void slots() {
  check(window_ring_slots(4096, 0, 4096, 16, 1 << 18) == 8192, "MTP's window of 4096, passes of 4096 rows: 8192 slots");
  check(window_ring_slots(4096, 64, 4096, 16, 1 << 18) == 8256, "  with the 64 positions it keeps for good: 8256");
  check(window_ring_slots(4096, 0, 1024, 16, 1 << 18) == 5120, "  passes of 1024 rows: 5120");
  check(window_ring_slots(4096, 0, 16, 64, 1 << 18) == 4096 + 128,
        "  passes shorter than the rounds' rows: the rounds'");
  // The sliding-window layers' (no sink) as they were sized before the MTP layer's joined them.
  bool as_before = true;
  for (const int window : {1, 8, 1025, 4096})
    for (const int rows_cap : {16, 64, 256, 4096})
      for (const int wide : {16, 64}) {
        const long long span = std::max(FLYX_ROUND_SLOTS * FLYX_MAX_ROWS + wide, rows_cap);
        const int ring = int((window + span + 63) / 64 * 64);
        as_before = as_before && window_ring_slots(window, 0, rows_cap, wide, 1 << 20) == ring;
      }
  check(as_before, "  without a sink: a sliding-window layer's slots as before");
  check(window_ring_slots(96, 16, 128, 16, 833) == 256 && window_ring_slots(96, 16, 128, 16, 256) == 0 &&
            window_ring_slots(96, 16, 128, 16, 255) == 0,
        "a cache one position longer than the ring: the ring; as long or shorter: a slot a position");
  check(window_ring_slots(0, 16, 128, 16, 1 << 20) == 0, "no window: a slot a position");
  check(window_ring_slots(4096, (1 << 18) - 4096, 4096, 16, 1 << 18) == 0,
        "a sink as long as the context leaves (mtp_sink clamped): a slot a position");
  check(window_ring_slots(INT_MAX, 0, 4096, 64, INT_MAX) == 0 &&
            window_ring_slots(INT_MAX - 64, 64, 4096, 64, INT_MAX) == 0,
        "a window of INT_MAX: a slot a position (no int overflow past the cap)");
}

// A model of the MTP layer's ring at the defaults: a prompt in passes of 4096 rows, checkpoints in and after them, a
// reply in rounds, the next turn's prompt; each checkpoint restored after the positions past it went round the ring.
void mtp_checkpoints() {
  const int window = 4096, rows = 4096, wide = 16;
  for (const int sink : {0, 64}) {
    const std::string at = sink ? " (a sink of 64)" : " (no sink)";
    const int n = window_ring_slots(window, sink, rows, wide, 1 << 18);
    const Layer mtp{window, sink, 1};
    Ring r(n, sink);
    // The ring the MTP layer had: its sink and window and two rounds' rows, or a pass's rows (its window inside them).
    const int had = int((sink + std::max<long long>(window + 2 * FLYX_MAX_ROWS, rows) + 63) / 64 * 64);
    Ring old(had, sink);
    for (int p = 0; p < 2 * rows; p += rows) {
      mtp.wrote(r, p, rows);
      mtp.wrote(old, p, rows);
    }
    const Ring::Copy after_pass = r.copy(2 * rows, window);  // a checkpoint where the passes end
    // A pass of 4096 rows from 8192 that keeps the state at its first boundary past it (prefill_snapshot: a message
    // boundary inside the pass): the ring's at its end.
    const int mid = 2 * rows + 64;
    mtp.wrote(r, 2 * rows, rows);
    mtp.wrote(old, 2 * rows, rows);
    check(mtp.reads(r, mid) && !mtp.reads(old, mid),
          "a checkpoint inside a pass of 4096 rows: its window held" + at + "; the ring the MTP layer had lost it");
    const Ring::Copy inside = r.copy(mid, window);
    check(int(inside.held.size()) == sink + window && int(after_pass.held.size()) == sink + window &&
              window_ring_keep_rows(n, sink, window) == sink + window,
          "  a checkpoint's copy: the sink and the window (" + std::to_string(sink + window) + " of the ring's " +
              std::to_string(n) + " slots), whatever the passes' rows");
    // The reply's rounds (16 rows from wherever the last accepted), then the next turn's prompt: past the ring.
    int pos = 3 * rows;
    for (int i = 0; i < 300; ++i) {
      mtp.wrote(r, pos, 16);
      pos += 1 + i % 16;
    }
    mtp.wrote(r, pos, rows);
    pos += rows;
    check(mtp.reads(r, pos) && !mtp.reads(r, 2 * rows) && !mtp.reads(r, mid),
          "  the positions past them gone round the ring: the window at the sequence's position held, theirs not");
    // Restored (copy_checkpoint_state back): each one's window, the newer first, then the older, then again.
    r.restore(inside);
    check(mtp.reads(r, mid), "  the one inside the pass restored: its window from its copy");
    mtp.wrote(r, mid, 600);  // rows after it, then the older one
    r.restore(after_pass);
    const bool older = mtp.reads(r, 2 * rows);
    r.restore(inside);
    check(older && mtp.reads(r, mid), "  the older restored after it, then it again: each one's window");
    check(r.has(0, sink), "  its first positions kept through every wrap");
    // The same copies loaded into a ring of other slots (a session whose passes take 1024 rows): the window there.
    Ring other(window_ring_slots(window, sink, 1024, wide, 1 << 18), sink);
    other.restore(inside);
    const bool loaded = mtp.reads(other, mid);
    other.restore(after_pass);
    check(loaded && mtp.reads(other, 2 * rows) && other.ring != r.ring,
          "  loaded into a ring of " + std::to_string(other.ring) + " slots: each one's window");
  }
}

// Rewinds (rewind_floor): ring_hi one past the highest position written since a reset or restore; a rewind to a
// position at or past the floor finds the window there in the ring, and one before it does not.  Sliding-window and
// MTP layers, with and without a sink, after rounds alone and past prefill passes.
void rewinds() {
  struct Case {
    Layer layer;
    int rows_cap;
    const char* what;
  };
  const Case cases[] = {{{96, 0, 1}, 128, "MTP, window 96"},
                        {{96, 16, 1}, 128, "MTP, window 96 and a sink of 16"},
                        {{4096, 0, 1}, 1024, "MTP, window 4096, passes of 1024 rows"},
                        {{1025, 0, 0}, 4096, "a sliding-window layer of 1025"},
                        {{8, 0, 0}, 64, "a sliding-window layer of 8"}};
  for (const Case& c : cases) {
    const Layer& L = c.layer;
    const int wide = 16, n = window_ring_slots(L.window, L.sink, c.rows_cap, wide, 1 << 20);
    Ring r(n, L.sink);
    int pos = 0, hi = 0;
    auto pass = [&](int rows) {
      L.wrote(r, pos, rows);
      pos += rows;
      hi = std::max(hi, pos);
    };
    auto floor = [&] { return int(window_ring_floor(hi, n, L.sink, L.window)); };
    bool whole = true;
    int in_place = 0;
    for (int i = 0; i < 4; ++i) {
      pass(c.rows_cap);
      if (hi > n) continue;
      ++in_place;
      whole = whole && floor() == 0;
      for (int p = 0; p <= pos; ++p) whole = whole && L.reads(r, p);
    }
    check(whole && in_place > 0, std::string(c.what) + ": until the ring has gone round, a rewind to any position");
    // Rounds of 16 rows, each accepting 1 to 16: as far back as a rewind reaches (FLYX_ROUND_SLOTS - 1 rounds) held.
    std::vector<int> starts;
    for (int i = 0; i < 40; ++i) {
      L.wrote(r, pos, 16);
      hi = std::max(hi, pos + 16);
      starts.push_back(pos);
      pos += 1 + (i * 7) % 16;
    }
    const int back = starts[starts.size() - (FLYX_ROUND_SLOTS - 1)];
    bool held = true;
    for (int p = back; p <= pos; ++p) held = held && p >= floor() && L.reads(r, p);
    check(held, std::string(c.what) + ": rounds alone, every rewind target at or past the floor, its window held");
    // A prefill pass after them (the next turn's prompt) of a few rows, then of a whole pass: what the floor says.
    for (const int rows : {16, c.rows_cap}) {
      Ring kept = r;
      const int kept_pos = pos, kept_hi = hi;
      pass(rows);
      bool safe = true;
      for (int p = std::max(0, back - 2 * L.window); p <= pos; ++p)
        if (p >= floor()) safe = safe && L.reads(r, p);
      const int f = floor();
      const bool tight = f <= L.window + L.sink || (L.reads(r, f) && !L.reads(r, f - 1));
      check(safe && tight, std::string("  past a pass of ") + std::to_string(rows) +
                               " rows: at or past the floor (" + std::to_string(f) +
                               ") the window held, before it not");
      r = kept;
      pos = kept_pos;
      hi = kept_hi;
    }
    // A restore: the ring as the checkpoint copied it, ring_hi its position.  Rewinds into the rounds after it held.
    const int at = pos;
    const Ring::Copy ckp = r.copy(at, L.window);
    pass(c.rows_cap);
    pass(c.rows_cap);
    r.restore(ckp);
    pos = hi = at;
    for (int i = 0; i < 8; ++i) {
      L.wrote(r, pos, 16);
      hi = std::max(hi, pos + 16);
      pos += 16;
    }
    held = true;
    for (int p = at; p <= pos; ++p) held = held && (p < floor() || L.reads(r, p));
    for (int p = pos - (FLYX_ROUND_SLOTS - 1) * 16; p <= pos; ++p) held = held && p >= floor();
    check(held, "  restored, then rounds: since the checkpoint, at or past the floor its window held, and as far "
                "back as a rewind reaches at or past it");
  }
}
// The pass ring's slots: the window and the pass's rows in whole 64s, for any window and pass (no cap of their own),
// and the session's ring the same whatever the pass.
void pass_ring_slots() {
  bool whole = true;
  for (const int window : {1, 128, 512, 1000, 1024, 2048, 4096, 8192})
    for (const int rows : {17, 256, 512, 1024, 2048, 3000, 4096, 8192, 16384}) {
      const int64_t n = sz::window_pass_ring_slots(window, rows);
      whole = whole && n % 64 == 0 && n >= window + rows && n < window + rows + 64;
    }
  check(whole, "a pass ring: the window and the pass's rows, in whole 64s, whatever the window and the pass");
  check(sz::window_pass_ring_slots(4096, 4096) == 8192 && sz::window_pass_ring_slots(2048, 2048) == 4096 &&
            sz::window_pass_ring_slots(128, 2048) == 2176 && sz::window_pass_ring_slots(1024, 8192) == 9216,
        "  a window of 4096 with passes of 4096 rows: 8192 slots; 2048 with 2048: 4096; gpt-oss's 128 with 2048: 2176");
  check(sz::window_pass_ring_slots(0, 4096) == 0 && sz::window_pass_ring_slots(4096, 0) == 0,
        "  no window or no rows: none");
  // The session's ring at the default rows_cap (256) whatever the passes the plan's pass ring takes.
  const int session = window_ring_slots(4096, 0, 256, 16, 1 << 20);
  check(session == 4352 && window_ring_room(session, 0, 4096) == 256,
        "a window of 4096: the session's ring 4352 slots, 256 rows of room, for passes of any width");
  const sz::WindowPassRingPlanes bf16 = sz::window_pass_ring_planes(2176, 8, 64, false);
  check(bf16.k == 0 && bf16.v == 2176ull * 8 * 64 * 2 && bf16.bytes == 2 * bf16.v && bf16.ks == 0 && bf16.vs == 0,
        "  gpt-oss's planes (8 heads of 64, binary16): K then V, 2.1 MiB each, no scales");
  const sz::WindowPassRingPlanes fp8 = sz::window_pass_ring_planes(100, 3, 32, true);
  const uint64_t values = sz::align_up(100ull * 3 * 32, 256), scales = sz::align_up(100ull * 3 * 4, 256);
  check(fp8.v == values && fp8.ks == 2 * values && fp8.vs == 2 * values + scales &&
            fp8.bytes == 2 * values + 2 * scales && fp8.v % 256 == 0 && fp8.ks % 256 == 0 && fp8.vs % 256 == 0,
        "  FP8: e4m3 K and V, then their scales, each plane from a 256-byte boundary");
}

// What a pass ring takes the cache's passes to: no bound of the ring's; without one, rows_cap or the ring's room.
void pass_rows() {
  check(window_ring_pass_rows(4352, 0, 4096, 256, true) == INT64_MAX,
        "a pass ring: passes as wide as the plan's buffers, whatever the session's ring");
  check(window_ring_pass_rows(4352, 0, 4096, 256, false) == 256 &&
            window_ring_pass_rows(4352, 0, 4000, 256, false) == 352 &&
            window_ring_pass_rows(320, 0, 128, 256, false) == 256,
        "  none: the ring's room past the window, at least rows_cap");
}

// Copies cut where either ring wraps: every position once, in order, each run in whole slots of both.
void runs() {
  bool ok = true;
  for (const int64_t a : {0, 64, 320, 4352})
    for (const int64_t b : {0, 64, 2176, 8192})
      for (const int64_t first : {0, 5, 63, 64, 4000, 100000})
        for (const int64_t count : {0, 1, 63, 64, 65, 2000}) {
          if ((a && count > a) || (b && count > b)) continue;
          int64_t at = first;
          for (const auto& r : pass_ring_runs(first, count, a, b)) {
            ok = ok && r.first == at && r.count > 0;
            ok = ok && (!a || r.first % a + r.count <= a) && (!b || r.first % b + r.count <= b);
            at += r.count;
          }
          ok = ok && at == first + count;
        }
  check(ok, "a copy's runs: every position once, in order, none across either ring's end");
  const auto w = pass_ring_runs(4300, 100, 4352, 2176);
  check(w.size() == 2 && w[0].first == 4300 && w[0].count == 52 && w[1].first == 4352 && w[1].count == 48,
        "  positions 4300 to 4399 between rings of 4352 and 2176 slots: two runs, cut at 4352");
}

// The plan's pass rings: one the caches take in turn, as large as the largest of theirs; a cache a later layer reads
// (kv_shared) its own after it.
void layout() {
  const std::vector<PassRingCache> caches = {{0, 1024, 16, 256, false, false},
                                             {2, 1024, 16, 256, false, true},
                                             {3, 512, 8, 128, false, false},
                                             {5, 4096, 4, 64, true, false}};
  const auto L = pass_ring_layout(caches, 6, 4096);
  const auto planes = [](int64_t window, int nkv, int hd, bool fp8) {
    return sz::window_pass_ring_planes(sz::window_pass_ring_slots(window, 4096), nkv, hd, fp8).bytes;
  };
  const uint64_t shared =
      std::max({planes(1024, 16, 256, false), planes(512, 8, 128, false), planes(4096, 4, 64, true)});
  check(L.place.size() == 6 && L.place[1].slots == 0 && L.place[4].slots == 0,
        "the pass rings: none for a cache no pass ring takes");
  check(L.place[0].at == 0 && L.place[3].at == 0 && L.place[5].at == 0 && L.place[2].at == shared &&
            L.bytes == shared + planes(1024, 16, 256, false) && L.place[2].at % 256 == 0,
        "  one shared at the start, as large as its largest cache's; a cache a later layer reads its own after it");
  check(L.place[5].slots == 8192 && L.place[5].planes.ks > 0 && L.place[0].slots == 5120,
        "  each its window and the pass's rows (4096 and 4096: 8192 slots; 1024 and 4096: 5120)");
  check(pass_ring_layout({}, 6, 4096).bytes == 0 && pass_ring_layout(caches, 6, 0).bytes == 0,
        "  no such cache, or no rows: no bytes");
  const auto narrow = pass_ring_layout(caches, 6, 2048), wide = pass_ring_layout(caches, 6, 8192);
  check(narrow.bytes < L.bytes && L.bytes < wide.bytes, "  the bytes grow with the pass, priced for each width");
}

// A pass ring on the ring model: slots holding positions (-1: never written, garbage; -2: zeroed), session and pass
// rings at p % slots (no sink).  Passes of `wide` rows from `start` through the pass ring beside passes of the ring's
// room on a ring of its own: every wide row's window in the pass ring, every slot an attention may read there finite,
// and the session's ring as the narrow passes leave it at each wide pass's end.  `stale`: rejected rows past the start
// in the ring first (a rewind's), and the pass ring's slots another cache's.
bool wide_passes(int window, int wide, int start, bool stale) {
  const int ring = window_ring_slots(window, 0, 256, 16, 1 << 24), room = window_ring_room(ring, 0, window);
  const int slots = int(sz::window_pass_ring_slots(window, wide));
  Ring narrow(ring, 0), through(ring, 0);
  for (Ring* r : {&narrow, &through}) {
    r->write(0, start);
    if (stale) r->write(start, start + 16);  // a round's rejected rows, then the rewind to start
  }
  std::vector<int> pass(size_t(slots), stale ? 7 : -1);
  const int end = start + 3 * wide + 77;
  bool ok = true;
  for (int pos = start, narrow_at = start; pos < end;) {
    const int rows = std::min(wide, end - pos);
    // narrow passes up to the same end, each row's window held when it attends
    for (; narrow_at < pos + rows;) {
      const int n = std::min(room, pos + rows - narrow_at);
      narrow.write(narrow_at, narrow_at + n);
      ok = ok && narrow.has(narrow_at - window + 1, narrow_at + n);  // each row's window: within these
      narrow_at += n;
    }
    // the wide pass: clear, copy in, write, attend, copy back
    const auto c = window_pass_copies(pos, rows, window, ring, slots);
    for (const auto& r : pass_ring_runs(c.clear_first, c.clear_count, slots, 0))
      for (int64_t p = r.first; p < r.first + r.count; ++p) pass[size_t(p % slots)] = -2;
    for (const auto& r : pass_ring_runs(c.in_first, c.in_count, ring, slots))
      for (int64_t p = r.first; p < r.first + r.count; ++p)
        pass[size_t(p % slots)] = through.held[size_t(through.slot(int(p)))];
    for (int p = pos; p < pos + rows; ++p) pass[size_t(p % slots)] = p;
    for (int k = std::max(0, pos - window + 1); k < pos + rows; ++k) ok = ok && pass[size_t(k % slots)] == k;
    ok = ok && std::none_of(pass.begin(), pass.end(), [](int v) { return v == -1; });
    for (const auto& r : pass_ring_runs(c.back_first, c.back_count, slots, ring))
      for (int64_t p = r.first; p < r.first + r.count; ++p)
        through.held[size_t(through.slot(int(p)))] = pass[size_t(p % slots)];
    ok = ok && through.held == narrow.held;
    pos += rows;
  }
  return ok;
}

void wide_pass_model() {
  bool ok = true;
  for (const int window : {128, 1000, 1024, 2048, 4096})
    for (const int wide : {512, 2048, 4096, 8192})
      for (const int start : {0, 77, 5000})
        for (const bool stale : {false, true}) ok = ok && wide_passes(window, wide, start, stale);
  check(ok, "passes of 512 to 8192 rows through the pass ring, windows of 128 to 4096: every row's window there, "
            "nothing unwritten an attention reads, the session's ring as narrow passes leave it");
}

// A checkpoint's copy against the ring it is taken from, at every position of sequences written in order: the sink's
// positions and the window before the position, each where slot_of keeps it, in one run of slots or in two.  Made
// later, the rows from its position on written meanwhile (a checkpoint inside a pass, prefill_snapshot's, the pass
// gone on by as many rows as ring_snap_cap allows; a checkpoint whose rings go to host memory after the passes and
// rounds that follow it, flyx_seq::ckp_late), it is the same copy up to window_ring_room rows, the slots before the
// window holding the last of them, and no longer with one row more: what window_ring_keeps says, by which a launch
// sends the copy ahead of it and a copy that comes too late is not made.
void copies() {
  struct Case {
    int window, sink, rows_cap;
  };
  const Case cases[] = {{8, 0, 32}, {96, 16, 128}, {96, 0, 128}, {1024, 0, 6016}, {4096, 64, 4096}};
  bool exact = true, wrapped = false, lagged = true, stale = false, tight = true;
  int whole = 0;  // the copies of a whole window, which a row past the room changes
  for (const Case& c : cases) {
    const int n = window_ring_slots(c.window, c.sink, c.rows_cap, 16, 1 << 20);
    const int room = window_ring_room(n, c.sink, c.window);
    exact = exact && room == n - c.window - c.sink &&
            room >= std::max(c.rows_cap, FLYX_ROUND_SLOTS * FLYX_MAX_ROWS + 16);
    Ring r(n, c.sink);
    const int step = c.rows_cap > 512 ? 331 : 7;
    for (int pos = 0; pos < 3 * n; pos += step) {
      r.write(pos, pos + step);
      const int at = pos + step;
      const WindowKeep keep = window_ring_keep(at, c.sink, c.window);
      const Ring::Copy copy = r.copy(at, c.window);
      exact = exact && keep.sink_n == std::min(at, c.sink) && keep.lo == std::max(c.sink, at - c.window) &&
              keep.n == std::max(0, at - keep.lo) && int(copy.held.size()) == keep.rows() &&
              keep.rows() <= window_ring_keep_rows(n, c.sink, c.window);
      for (int j = 0; exact && j < keep.rows(); ++j)
        exact = copy.held[size_t(j)] == (j < keep.sink_n ? j : keep.lo + (j - keep.sink_n));
      wrapped = wrapped || window_ring_runs(keep.lo, keep.n, n, c.sink).n[1] > 0;
      // A checkpoint at `at` copied after the rows up to at + room were written: its window still there.  The row at
      // at + room takes the slot of the window's first position.
      Ring later = r;
      later.write(at, at + room);
      const Ring::Copy late = later.copy(at, c.window);
      lagged = lagged && late.held == copy.held && window_ring_keeps(at, room, at + room);
      stale = stale || (keep.lo > c.sink && !later.has(keep.lo - 1, keep.lo));
      if (at - c.window < c.sink) continue;
      later.write(at + room, at + room + 1);
      tight = tight && later.copy(at, c.window).held != copy.held && !later.has(keep.lo, keep.lo + 1) &&
              !window_ring_keeps(at, room, at + room + 1);
      ++whole;
    }
  }
  check(exact, "a checkpoint's copy: the sink's positions and the window before its position, in order");
  check(wrapped, "  from two runs of slots where the window wraps");
  check(lagged && stale, "  made after the rows of the ring's room past its position (the slots beside its sink and "
                         "window): the same copy, the position before its window overwritten, and kept by the rule");
  check(tight && whole > 0, "  made a row later than that: the window's first position gone, and not kept by the "
                            "rule (" + std::to_string(whole) + " copies)");
}
// The page-locked blocks of a copy made late, beside the last rounds before it (late_blocks_due): rounds that keep
// `kept` of their `rows` rows, two in flight, from a checkpoint in rings with `room` rows past their window.  None
// while the rounds to come can make one each, no round more than its share of what is left, and at most one left for
// the launch the copy is due ahead of.
void late_blocks() {
  constexpr int kBlocks = 80, kBeyond = 16, kInFlight = 2;
  struct Case {
    int room, rows, kept;
  };
  bool late = true, share = true, ready = true;
  for (const Case& c : {Case{256, 1, 1}, Case{512, 5, 3}, Case{512, 16, 6}, Case{4096, 1, 1}, Case{4096, 5, 5}}) {
    int left = kBlocks;
    for (int64_t end = kInFlight * c.rows + kBeyond; window_ring_keeps(0, c.room, end); end += c.kept) {
      const int64_t rows_left = c.room - end;
      const int n = late_blocks_due(left, c.kept, rows_left);
      late = late && (n == 0 || rows_left <= kBlocks * c.kept);
      share = share && n >= 0 && n <= left && (rows_left <= c.kept || n <= left * c.kept / rows_left);
      left -= n;
    }
    ready = ready && left <= 1;
  }
  check(late, "a late copy's page-locked blocks: none while the rounds to come can make one each");
  check(share, "  then no round makes more than its share of what is left");
  check(ready, "  all of them there when the copy is due");
  check(late_blocks_due(kBlocks, 1, 0) == kBlocks && late_blocks_due(kBlocks, 2.6, -3) == kBlocks &&
            late_blocks_due(0, 1, 9) == 0,
        "  all where the copy is due already, none of a copy without rings");
}
}  // namespace

// A checkpoint slot's way to a block with room for a checkpoint at pos (pick_checkpoint_block): a spare with room, the
// narrowest; a new one within what the blocks may take; unpinned blocks first only where the caller waits anyway.
void checkpoint_block_picks() {
  constexpr size_t kMiB = 1 << 20, kMost = 64 * kMiB;
  const std::vector<int> spares = {256, 2048, INT_MAX, 1024};
  const BlockPick spare = pick_checkpoint_block(spares, 900, kMiB, 60 * kMiB, 8 * kMiB, 0, kMost, false);
  check(spare.spare == 3 && !spare.pin && !spare.unpin_spares, "a spare with room: the narrowest, nothing pinned");
  check(pick_checkpoint_block(spares, 1 << 20, kMiB, 0, 0, 0, kMost, false).spare == 2,
        "  the whole window's for any position");
  const BlockPick none = pick_checkpoint_block({}, 900, kMiB, 63 * kMiB, 0, 0, kMost, false);
  check(none.pin && !none.unpin_spares && !none.unpin_own, "no spare: a new one where it fits");
  const std::vector<int> narrow = {256, 1024};
  const BlockPick later = pick_checkpoint_block(narrow, 4096, 2 * kMiB, 63 * kMiB, 8 * kMiB, kMiB, kMost, false);
  check(later.spare < 0 && !later.pin && !later.unpin_spares && !later.unpin_own,
        "  none now where it does not and the caller does not wait: nothing unpinned beside a round");
  const BlockPick room = pick_checkpoint_block(narrow, 4096, 2 * kMiB, 63 * kMiB, 8 * kMiB, kMiB, kMost, true);
  check(room.pin && room.unpin_spares && !room.unpin_own, "  the spares unpinned first where the caller waits");
  const BlockPick own = pick_checkpoint_block({}, 4096, 2 * kMiB, 63 * kMiB, 0, kMiB, kMost, true);
  check(own.pin && !own.unpin_spares && own.unpin_own, "  then the slot's own narrower block");
}

// The positions a checkpoint slot's block is made for (checkpoint_block_positions), from what it holds at no position
// and at every one: every position where the windows add no more than an eighth, so that the block pinned before a
// sequence's first prompt serves a prompt of any length; else the checkpoint's position to a power of two, from 256.
void checkpoint_block_sizes() {
  constexpr size_t kStates = size_t{64} << 20;  // the recurrent states, at every position
  check(checkpoint_block_positions(0, kStates, kStates) == INT_MAX, "recurrent states alone: every position");
  check(checkpoint_block_positions(0, kStates, kStates + kStates / 8) == INT_MAX,
        "  windows of an eighth of them: every position, from a checkpoint at 0");
  check(checkpoint_block_positions(1000, kStates, kStates + kStates / 8 + 1) == 1024,
        "  a byte more: the checkpoint's position to a power of two");
  check(checkpoint_block_positions(0, 100, 112) == INT_MAX && checkpoint_block_positions(0, 100, 113) == 256,
        "  an eighth rounded down");
  check(checkpoint_block_positions(0, kStates, 2 * kStates) == 256 && checkpoint_block_positions(255, 0, 1) == 256 &&
            checkpoint_block_positions(256, 0, 1) == 256 && checkpoint_block_positions(257, 0, 1) == 512,
        "  at least 256 positions");
  check(checkpoint_block_positions(262144, 0, 1) == 262144 && checkpoint_block_positions(262145, 0, 1) == 524288 &&
            checkpoint_block_positions(INT_MAX - 1, 0, 1) == 1 << 30,
        "  a power of two, at most 2^30");
  check(checkpoint_block_positions(5000, 0, 0) == INT_MAX, "  a block that holds nothing: every position");
}

int main() {
  constexpr size_t gran = 2097152, spill = 78592;
  for (size_t arena : {gran - spill, gran - spill + 1, gran}) {
    const size_t forced = ((arena + spill + gran - 1) / gran) * gran;
    check(arena + spill + flyx::cuda::arena_padding(arena, spill, gran) == forced,
          "automatic pageable spill bounds the forced spill at the same granule");
  }
  flyx::test::print_passes = true;
  slots();
  mtp_checkpoints();
  rewinds();
  pass_ring_slots();
  pass_rows();
  runs();
  layout();
  wide_pass_model();
  copies();
  late_blocks();
  checkpoint_block_picks();
  checkpoint_block_sizes();
  return flyx::test::finish("window_ring_test");
}
