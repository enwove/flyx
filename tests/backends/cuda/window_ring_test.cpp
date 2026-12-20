// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Caches kept as a ring of slots that every checkpoint copies to host memory (backends/cuda/runtime/window_ring.h):
// their slots at the cache's edges and for the windows options may give, and, on a model of the device's ring
// (KvRef::slot_of: a sink kept for good, the other positions in turn), what they hold through prefill passes, rounds,
// checkpoints, restores and rewinds as runtime/runner.cpp drives them.  The MTP layer's entries (a position behind the
// sequence's) as a sliding-window layer's rows.  A sliding-window layer's own ring (window_cache_ring_slots) at the
// automatic 256-row pass: room for a 2048-row pass past the window at long contexts (Muse Glimmer 1.5's, Gemma 4's
// and gpt-oss's windows), narrower for caches of wide rows, rows_cap's ring at short contexts, as the model tree sizes
// it.
#include "backends/cuda/runtime/window_ring.h"
#include "backends/cuda/runtime/checked_size.h"
#include "core/interfaces/model_tree.h"
#include "tests/common/check.h"

#include <memory>

#include <algorithm>
#include <climits>
#include <string>
#include <vector>

namespace {

using flyx::cuda::window_cache_ring_slots;
using flyx::cuda::window_ring_floor;
using flyx::cuda::window_ring_slots;
namespace op_sizing = flyx::interfaces::op_sizing;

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
  // A checkpoint's copy (copy_checkpoint_state): the slots before min(pos, ring), as they are; a restore puts them
  // back.
  std::vector<int> copy(int pos) const { return {held.begin(), held.begin() + std::min(pos, ring)}; }
  void restore(const std::vector<int>& c) { std::copy(c.begin(), c.end(), held.begin()); }
};

// A layer the ring holds, from the sequence's side.  A sliding-window layer's row at p reads [p - window + 1, p], a
// pass from p writing p on.  The MTP layer keeps (hidden at j, token j + 1) as entry j: a pass from p writes entries
// p - 1 on, and its first draft step at p reads its sink and [p - window, p - 1], writing entry p - 1 itself
// (regions/layers.cpp: mtp_context, mtp_draft_attention through kv_window).  `lag`: 1 for the MTP layer's.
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
    const std::vector<int> after_pass = r.copy(2 * rows);  // a checkpoint where the passes end
    // A pass of 4096 rows from 8192 that keeps the state at its first boundary past it (prefill_snapshot: a message
    // boundary inside the pass): the ring's at its end.
    const int mid = 2 * rows + 64;
    mtp.wrote(r, 2 * rows, rows);
    mtp.wrote(old, 2 * rows, rows);
    check(mtp.reads(r, mid) && !mtp.reads(old, mid),
          "a checkpoint inside a pass of 4096 rows: its window held" + at + "; the ring the MTP layer had lost it");
    const std::vector<int> inside = r.copy(mid);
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
    for (int i = 0; i < 4; ++i) pass(c.rows_cap);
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
    const std::vector<int> ckp = r.copy(at);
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

// The attention block's pass bound past its window and sink (alloc_state: seq_limits' max_rows), at least rows_cap.
int pass_rows(int ring, int window, int sink, int rows_cap) { return std::max(rows_cap, ring - window - sink); }

// The automatic 256-row pass (kDefaultRingSessionRowsCap) and 16-row rounds, binary16 sliding-window K/V: the
// architectures' windows and heads at long contexts keep room for a 2048-row pass past the window, a planner's wider
// pass then runs as one; caches of wide rows widen by what 4 MiB of binary16 rows holds; short contexts keep the
// 256-row ring.
void wide_passes() {
  constexpr int kRows = int(op_sizing::kDefaultRingSessionRowsCap), kWide = 16, kLong = 131072 + 32;
  struct Case {
    const char* what;
    int window, n_kv, head_dim, ring, rows;  // the ring at kLong and the pass it bounds
  };
  const Case cases[] = {
      {"Muse Glimmer 1.5 (window 2048, 2 K/V heads of 128)", 2048, 2, 128, 4096, 2048},
      {"Gemma 4 (window 1024, 2 K/V heads of 256)", 1024, 2, 256, 3072, 2048},
      {"Gemma 4 (window 512, 1 K/V head of 256)", 512, 1, 256, 2560, 2048},
      {"gpt-oss (window 128, 8 K/V heads of 64)", 128, 8, 64, 2176, 2048},
      {"window 1024, 8 K/V heads of 256 (8 KiB a slot: 512 slots of room)", 1024, 8, 256, 1792, 768},
      {"window 1024, 16 K/V heads of 256 (16 KiB a slot: 256 slots of room)", 1024, 16, 256, 1536, 512},
      {"window 1024, 64 K/V heads of 512 (128 KiB a slot: under a tile of room)", 1024, 64, 512, 1280, 256},
  };
  for (const Case& c : cases) {
    const std::string at = c.what;
    const int base = window_ring_slots(c.window, 0, kRows, kWide, kLong);
    const int ring = window_cache_ring_slots(c.window, 0, kRows, kWide, kLong, c.n_kv, c.head_dim);
    const int rows = pass_rows(ring, c.window, 0, kRows);
    check(ring == c.ring && rows == c.rows, at + ": " + std::to_string(ring) + " slots, passes of " +
                                                std::to_string(rows) + " rows (rows_cap's ring: " +
                                                std::to_string(base) + ")");
    check(ring % 64 == 0 && ring >= base && ring < kLong, at + ": whole tiles, never fewer slots than rows_cap's");
    const uint64_t added = uint64_t(ring - base) * op_sizing::kv_exact_row_bytes(c.n_kv, c.head_dim, false);
    check(added <= op_sizing::kWindowRingPassBytes, at + ": adds at most 4 MiB of binary16 K/V to the cache");
    // On the ring's model: a pass of `rows` rows, from the first position and from past a wrap, every row of it finds
    // its window once the pass has written all its rows (a checkpoint inside it too); past the bound and the slot the
    // row's own entry takes, the first row's window is overwritten.
    const Layer swa{c.window, 0, 0};
    for (const int p : {0, 5 * ring + 7}) {
      Ring r(ring, 0);
      swa.wrote(r, 0, p);
      swa.wrote(r, p, rows);
      bool held = true;
      for (int q = p; q < p + rows; ++q) held = held && swa.reads(r, q);
      check(held, at + ": a pass of " + std::to_string(rows) + " rows from " + std::to_string(p) +
                      " keeps every row's window");
    }
    const int past = 5 * ring + 7;
    Ring over(ring, 0);
    swa.wrote(over, 0, past);
    swa.wrote(over, past, rows + 2);
    check(!swa.reads(over, past), at + ": a pass two rows past the bound loses its first row's window");
  }
  // Short contexts keep rows_cap's ring: the widened ring would take past half of their positions.
  check(window_cache_ring_slots(2048, 0, kRows, kWide, 8192 + 32, 2, 128) == 4096 &&
            window_cache_ring_slots(2048, 0, kRows, kWide, 8192 - 1, 2, 128) ==
                window_ring_slots(2048, 0, kRows, kWide, 8192 - 1),
        "Muse at 8192 positions and a round's: widened; at 8191: rows_cap's ring (2304)");
  check(window_cache_ring_slots(128, 0, kRows, kWide, 4096 + 32, 8, 64) == 384 &&
            window_cache_ring_slots(128, 0, kRows, kWide, 4352, 8, 64) == 2176,
        "gpt-oss at 4096 positions: rows_cap's 384 slots; at 4352: the 2176-slot ring");
  check(window_cache_ring_slots(1024, 0, kRows, kWide, 6144, 2, 256) == 3072 &&
            window_cache_ring_slots(1024, 0, kRows, kWide, 6143, 2, 256) == 1280 &&
            window_cache_ring_slots(512, 0, kRows, kWide, 5120, 1, 256) == 2560 &&
            window_cache_ring_slots(512, 0, kRows, kWide, 5119, 1, 256) == 768,
        "Gemma 4's windows: widened from twice the ring's positions, rows_cap's ring below");
}

// What never widens, and how the bound meets the formula's edges.
void wide_pass_edges() {
  constexpr int kWide = 16, kLong = 131072 + 32;
  // rows_cap at or past the pass the ring keeps room for (--prefill-chunk 2048 or 4096): rows_cap's ring.
  for (const int rows_cap : {2048, 4096})
    check(window_cache_ring_slots(2048, 0, rows_cap, kWide, kLong, 2, 128) ==
              window_ring_slots(2048, 0, rows_cap, kWide, kLong),
          "rows_cap " + std::to_string(rows_cap) + ": the ring of its own passes");
  // Nothing bounds a pass (rows_cap INT32_MAX), or rows_cap's ring is not fewer slots than the positions: linear.
  check(window_cache_ring_slots(2048, 0, INT_MAX, kWide, kLong, 2, 128) == 0 &&
            window_cache_ring_slots(2048, 0, 256, kWide, 2304, 2, 128) == 0,
        "linear stays linear: rows_cap INT32_MAX, a context no longer than rows_cap's ring");
  check(window_cache_ring_slots(0, 0, 256, kWide, kLong, 2, 128) == 0, "no window: a slot a position");
  check(window_cache_ring_slots(2048, 0, 256, kWide, kLong, 0, 128) == window_ring_slots(2048, 0, 256, kWide, kLong),
        "no K/V heads: rows_cap's ring");
  // A small explicit pass (16 rows, the tiny models' tests) at their 512 positions: the ring they wrap.
  check(window_cache_ring_slots(8, 0, 16, kWide, 512 + 32, 2, 16) == window_ring_slots(8, 0, 16, kWide, 512 + 32),
        "16-row passes at 512 positions: rows_cap's ring");
  // A sink in front of the window: the ring in whole tiles, the pass past the sink and window as wide.
  const int sunk = window_cache_ring_slots(1024, 4, 256, kWide, kLong, 2, 128);
  check(sunk == 3136 && pass_rows(sunk, 1024, 4, 256) == 2108, "a 4-position sink: 3136 slots, passes of 2108 rows");
  // Wide rounds (64 rows) past rows_cap: the room counts from the ring the rounds already take.
  check(window_cache_ring_slots(1024, 0, 16, 64, kLong, 16, 256) == window_ring_slots(1024, 0, 16, 64, kLong) + 256,
        "16-row passes beside 64-row rounds, 16 KiB slots: 256 slots past the rounds' 1152");
  // A window of INT_MAX: a slot a position (no int overflow).
  check(window_cache_ring_slots(INT_MAX, 0, 256, 64, INT_MAX, 2, 128) == 0, "a window of INT_MAX: a slot a position");
}

// The model tree's bound and unbound sizings of a window cache take the backend's count (an OWNER session's manifests
// state its slots: kv_plane_fit.h), binary16 or fp8 alike.
void model_tree_agrees() {
  namespace fi = flyx::interfaces;
  struct Case {
    int window, n_kv, head_dim, rows_cap, wide;
    int64_t kv_cap;
  };
  const Case cases[] = {{2048, 2, 128, 256, 16, 131072 + 32}, {2048, 2, 128, 256, 16, 4096 + 32},
                        {1024, 16, 256, 256, 64, 32768 + 64}, {128, 8, 64, 256, 16, 4352},
                        {128, 8, 64, 4096, 16, 131072 + 32},  {8, 2, 16, 16, 16, 512 + 32}};
  bool same = true;
  for (const Case& c : cases)
    for (const bool fp8 : {false, true}) {
      fi::KvCache kv;
      kv.n_kv = c.n_kv;
      kv.head_dim = c.head_dim;
      kv.window = c.window;
      fi::ManifestRequest req;
      req.kv_fp8 = fp8;
      req.context = c.kv_cap - 32;
      auto g = std::make_shared<fi::SessionKvGeometry>();
      g->kv_cap = c.kv_cap;
      g->rows_cap = c.rows_cap;
      g->wide_rows = c.wide;
      req.kv_geometry = g;
      const int backend =
          window_cache_ring_slots(c.window, 0, c.rows_cap, c.wide, int(c.kv_cap), c.n_kv, c.head_dim);
      same = same && kv.ring_slots(req) == backend;
      kv.allow_fp8 = false;
      same = same && kv.ring_slots(req) == backend;
    }
  check(same, "the model tree's bound ring is the backend's for every window, context and K/V storage");
  // Unbound (the static sizing), at the default session's rows_cap: the same rule over the request's own context.
  fi::KvCache kv;
  kv.n_kv = 2, kv.head_dim = 128, kv.window = 2048;
  fi::ManifestRequest req;
  req.context = 131072;
  req.round_rows = 16;
  check(kv.ring_slots(req) == window_cache_ring_slots(2048, 0, 256, 16, 131072 + 32, 2, 128) &&
            kv.ring_slots(req) == 4096,
        "unbound: ring_session_rows_cap's ring widened alike (4096 slots at window 2048)");
}
}  // namespace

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
  wide_passes();
  wide_pass_edges();
  model_tree_agrees();
  return flyx::test::finish("window_ring_test");
}
