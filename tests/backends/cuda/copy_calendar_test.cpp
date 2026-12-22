// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The copy ring's calendar (backends/cuda/runtime/copy_calendar.h, option copy_calendar): the ring's positions in the
// bytes four fixed buffers took; chunks placed in read order, a copy's next chunk continuing its positions (those the
// two share once in the ring), the others first-in first-out; each item of a pass's stage order waiting for the last
// earlier one whose readers read what it writes; the lane starting items strictly in read order, or each as soon as
// what it waits for is given back (Walk).  Checked against a brute-force ring that tags every position with the copy
// and position it holds over random passes (every chunk's reader finds its own positions there, no deadlock), on the
// RTX 5070 Ti's 1M layout (Inkling-2-Mini, 4 of 8 copies in host memory) at 300K and 900K, and against the schedules
// of a QSA prompt pass's two staging slots and of the fixed buffers (copy_calendar=0).
#include "backends/cuda/runtime/copy_calendar.h"
#include "tests/common/check.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace cal = flyx::cuda::calendar;
using flyx::test::check;

// Inkling-2-Mini's copies at 2 bits: 8 KV heads, 128 dimensions, 8 words a position and head (codes 4,096 bytes every
// 16 positions), a binary16 pair a position and head (grids 32 bytes a position).
constexpr size_t kCodeGroup = 8 * 16 * 8 * 4, kGrid = 8 * 4;
// copy_chunk_positions at a cap of 1,048,608 positions, 64 splits, 16 chunks (the Stage 3 load log's buffers).
constexpr int64_t kBufferPositions = 73952;

size_t buffer_bytes(int64_t positions) {  // copy_chunk_span: one buffer's codes and grids, K's and V's
  return 2 * cal::round_up(size_t(positions / 16) * kCodeGroup, cal::kAlign) +
         2 * cal::round_up(size_t(positions) * kGrid, cal::kAlign);
}

// A pass's chunks as flyx_seq::plan_copy_chunks makes them at `anchor` over `splits` key splits in `chunks` chunks:
// chunk c the keys its splits read at every total from anchor + 1 to anchor + reach (a split's keys grow with the
// total), whole tiles; `copies` copies, one after the other.
std::vector<cal::Chunk> pass(int copies, int chunks, int64_t anchor, int splits = 64,
                             int64_t reach = 4096 + 16 + 3 * 64) {
  std::vector<cal::Chunk> out;
  const int64_t t0 = anchor + 1, t1 = anchor + reach;
  for (int k = 0; k < copies; ++k)
    for (int c = 0; c < chunks; ++c) {
      const int64_t s0 = int64_t(c) * splits / chunks, s1 = int64_t(c + 1) * splits / chunks;
      const int64_t lo = s0 * t0 / splits / cal::kTile * cal::kTile;
      const int64_t hi = (s1 * t1 / splits + cal::kTile - 1) / cal::kTile * cal::kTile;
      out.push_back({k, lo, hi});
    }
  return out;
}

std::vector<cal::Use> uses_of(const std::vector<cal::Chunk>& c, const std::vector<cal::Place>& p) {
  std::vector<cal::Use> u;
  for (size_t j = 0; j < c.size(); ++j) u.push_back(cal::use_of(c[j], p[j]));
  return u;
}

void geometry() {
  const size_t four = 4 * buffer_bytes(kBufferPositions);
  check(four == 170385408, "the 5070 Ti's four buffers at 1M: 170,385,408 bytes (the Stage 3 load log)");
  const cal::Layout l = cal::fit(four, kCodeGroup, kGrid);
  check(l.positions == 4 * kBufferPositions && l.bytes <= four,
        "their bytes as one ring: 295,808 positions, four buffers' worth (" + std::to_string(l.positions) + ")");
  const size_t codes = size_t(l.positions / 16) * kCodeGroup, grids = size_t(l.positions) * kGrid;
  check(l.part[0] == 0 && l.part[1] == codes && l.part[2] == 2 * codes && l.part[3] == 2 * codes + grids &&
            l.bytes == 2 * codes + 2 * grids,
        "sub-rings K codes, V codes, K grids, V grids, each after the one before");
  bool aligned = true, most = true;
  for (size_t bytes : {size_t(0), size_t(1000), size_t(1) << 20, four - 1, four + 18431, size_t(1) << 31}) {
    const cal::Layout f = cal::fit(bytes, kCodeGroup, kGrid);
    for (size_t p : f.part) aligned = aligned && p % cal::kAlign == 0;
    most = most && f.bytes <= bytes && f.positions % cal::kTile == 0 &&
           cal::layout(f.positions + cal::kTile, kCodeGroup, kGrid).bytes > bytes;
  }
  check(aligned && most, "fit: the most whole tiles whose sub-rings fit, each sub-ring 256-byte aligned");
  // Heterogeneous KV layers: layer A has larger code_group, layer B has larger grid.
  // Taking max(per-layer span) alone can fall short of calendar::layout(P, max_code, max_grid).bytes when copy_ring == 1.
  const size_t cg_a = 8 * 16 * 8 * 4, g_a = 4 * 4;
  const size_t cg_b = 4 * 16 * 8 * 4, g_b = 16 * 4;
  const int64_t P = 4096;
  const size_t span_a = cal::layout(P, cg_a, g_a).bytes;
  const size_t span_b = cal::layout(P, cg_b, g_b).bytes;
  const size_t max_cg = std::max(cg_a, cg_b), max_g = std::max(g_a, g_b);
  const size_t raw_chunk = std::max(span_a, span_b);
  const size_t cal_chunk = std::max(raw_chunk, cal::layout(P, max_cg, max_g).bytes);
  check(cal::fit(raw_chunk, max_cg, max_g).positions < P && cal::fit(cal_chunk, max_cg, max_g).positions >= P,
        "heterogeneous layers: calendar layout bytes guarantee >= copy_chunk_positions at copy_ring == 1");
}

// Of copy k's chunks, those that wait only for items of earlier copies (they land however long the copy's own reads
// take); the positions the lane copies for a pass, and the positions its chunks span.
int lead(const std::vector<int>& w, int chunks, int k) {
  int n = 0;
  for (int c = 0; c < chunks; ++c)
    if (w[size_t(k * chunks + c)] < k * chunks) ++n;
  return n;
}

int64_t copied(const std::vector<cal::Chunk>& c, const std::vector<cal::Place>& p) {
  int64_t n = 0;
  for (size_t j = 0; j < c.size(); ++j) n += std::max<int64_t>(0, c[j].hi - p[j].from);
  return n;
}

int64_t spanned(const std::vector<cal::Chunk>& c) {
  int64_t n = 0;
  for (const cal::Chunk& x : c) n += std::max<int64_t>(0, x.hi - x.lo);
  return n;
}

void five070ti() {
  const int64_t ring = 4 * kBufferPositions;
  struct Case {
    int64_t anchor;
    int chunks, lead_least;
  } cases[] = {{300000, 8, 6}, {921600, 16, 4}};
  for (const Case& cs : cases) {
    const auto chunks = pass(4, cs.chunks, cs.anchor);
    const auto places = cal::place(chunks, ring);
    const auto w = cal::waits(uses_of(chunks, places));
    const std::string at = std::to_string(cs.anchor);
    bool ahead = true;
    for (int k = 1; k < 4; ++k) ahead = ahead && lead(w, cs.chunks, k) >= cs.lead_least;
    check(ahead, at + ": " + std::to_string(cs.lead_least) + " or more of every copy's " +
                     std::to_string(cs.chunks) + " chunks land before its attention (four fixed buffers: 4)");
    const int64_t once = copied(chunks, places), twice = spanned(chunks);
    check(once < twice, at + ": the positions chunks share copied once where a copy's chunks continue each other: " +
                            std::to_string(once) + " positions, not " + std::to_string(twice));
  }
  const auto full = pass(4, 16, 1048576 - 4096 - 16 - 192 - 32);
  bool fit = true;
  for (const cal::Chunk& c : full) fit = fit && c.hi - c.lo <= kBufferPositions;
  check(fit, "1M: each chunk within a fixed buffer's positions");
}

// A brute-force ring: every position tagged with the copy and position the lane last wrote there.  The lane starts
// items as the calendar allows, strictly in read order or as each is free to (a chunk writes [from, hi) at its place);
// the reader takes items in order once started and checks every position of each chunk holds its own copy's, then gives
// it back.  Every item must start once (no deadlock) and every read hold.
void random_passes(bool read_order) {
  std::mt19937 rng(1234);
  bool reads_hold = true, all_started = true, in_ring = true, waits_hold = true, in_order = true;
  int joined = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    const int64_t ring = cal::kTile * int64_t(16 + rng() % 400);
    std::vector<cal::Chunk> chunks;
    std::vector<int> staging;  // -1: a chunk; else a staging's index
    const int copies = 1 + int(rng() % 5);
    for (int k = 0; k < copies; ++k) {
      if (rng() % 4 == 0) {
        staging.push_back(int(rng() % 3));
        chunks.push_back({-1 - k, 0, 0});
      }
      const int n = 1 + int(rng() % 12);
      const int64_t len = cal::kTile * int64_t(1 + rng() % (2 * (ring / cal::kTile)));
      const int64_t reach = cal::kTile * int64_t(rng() % 8);
      for (int c = 0; c < n; ++c) {
        const int64_t lo = len * c / n / cal::kTile * cal::kTile;
        int64_t hi = (len * (c + 1) / n + reach + cal::kTile - 1) / cal::kTile * cal::kTile;
        hi = std::min(hi, lo + ring / cal::kTile * cal::kTile);  // none longer than the ring
        if (rng() % 9 == 0) hi = lo;                            // empty
        chunks.push_back({k, lo, hi});
        staging.push_back(-1);
      }
    }
    const size_t n = chunks.size();
    const auto places = cal::place(chunks, ring);
    std::vector<cal::Use> uses;
    for (size_t j = 0; j < n; ++j)
      uses.push_back(staging[j] < 0 ? cal::use_of(chunks[j], places[j]) : cal::Use{1 + staging[j], 0, 1, 0});
    const auto w = cal::waits(uses);
    for (size_t j = 0; j < n; ++j) {
      if (staging[j] >= 0) continue;
      joined += places[j].joins;
      if (chunks[j].hi > chunks[j].lo)
        in_ring = in_ring && places[j].at >= 0 && places[j].at + chunks[j].hi - chunks[j].lo <= ring &&
                  places[j].at % cal::kTile == 0;
    }
    std::vector<std::pair<int, int64_t>> tag(size_t(ring), {INT32_MIN, -1});
    std::vector<std::pair<int, int>> slot_tag(3, {INT32_MIN, -1});
    std::vector<int> started(n, 0);
    size_t last = 0;
    cal::Walk walk(w, read_order);
    auto start_more = [&] {
      walk.start([&](size_t j, int after) {
        waits_hold = waits_hold && after == w[j] && after < int(walk.next());
        in_order = in_order && (!read_order || j >= last);
        last = j;
        ++started[j];
        if (staging[j] >= 0) {
          slot_tag[size_t(staging[j])] = {chunks[j].copy, int(j)};
          return;
        }
        const cal::Chunk& c = chunks[j];
        for (int64_t x = places[j].from; x < c.hi; ++x) tag[size_t(places[j].at + (x - c.lo))] = {c.copy, x};
      });
    };
    start_more();
    for (size_t j = 0; j < n; ++j) {
      if (!walk.reading() || walk.next() != j || started[j] != 1) {
        all_started = false;
        break;
      }
      if (staging[j] >= 0) {
        reads_hold = reads_hold && slot_tag[size_t(staging[j])] == std::make_pair(chunks[j].copy, int(j));
      } else {
        const cal::Chunk& c = chunks[j];
        for (int64_t x = c.lo; x < c.hi; ++x)
          reads_hold = reads_hold && tag[size_t(places[j].at + (x - c.lo))] == std::make_pair(c.copy, x);
      }
      walk.give_back();
      start_more();
    }
    all_started = all_started && !walk.reading() && std::count(started.begin(), started.end(), 1) == int64_t(n);
  }
  const std::string of = read_order ? "random passes: " : "random passes, each item as soon as it may: ";
  check(in_ring, of + "every chunk inside the ring at a whole tile");
  check(all_started, of + "every item starts once, before its reader needs it (no deadlock)");
  check(waits_hold && in_order, of + "none before what it waits for is given back" +
                                    (read_order ? ", nor before an item read sooner" : ""));
  check(reads_hold, of + "every chunk's reader finds its own copy's positions, shared ones included");
  check(joined > 0, of + "chunks continuing the one before (" + std::to_string(joined) + ")");
}

// The items a walk starts at once, then after each item given back, "item(the one it waits for)" of each.
std::string schedule(const std::vector<int>& waits, bool read_order) {
  std::string out;
  cal::Walk walk(waits, read_order);
  auto start = [&] {
    walk.start([&](size_t j, int after) {
      out += std::to_string(j) + (after >= 0 ? "(" + std::to_string(after) + ")" : "") + " ";
    });
  };
  start();
  while (walk.reading()) {
    out += "| ";
    walk.give_back();
    start();
  }
  return out;
}

void lane_order() {
  // A copy's 4 chunks in a ring of 3 (chunk 3 waits for chunk 0), then a staging used once: the staging waits for no
  // one but starts only after chunk 3 (strictly in order), and chunk 3 only once chunk 0 is given back.
  const std::vector<cal::Use> uses = {{0, 0, 32, 0}, {0, 32, 64, 32}, {0, 64, 96, 64}, {0, 0, 32, 0}, {1, 0, 1, 0}};
  const auto w = cal::waits(uses);
  check(w == std::vector<int>({-1, -1, -1, 0, -1}), "a ring of 3 chunks: the 4th waits for the 1st");
  check(schedule(w, true) == "0 1 2 | 3(0) 4 | | | | ",
        "the lane: 3 at once; the staging waits behind the 4th chunk, both once the 1st is given back");
  check(schedule(w, false) == "0 1 2 4 | 3(0) | | | | ", "  out of read order the staging starts at once");
  // Two chunks of one copy sharing positions [64, 96): the second continues the first in the ring and copies only
  // what it adds; its readers' positions overlap the first's, its copy does not, so it waits for no one.
  const std::vector<cal::Chunk> c = {{0, 0, 96}, {0, 64, 160}, {1, 0, 64}};
  const auto p = cal::place(c, 256);
  check(p[1].joins && p[1].at == 64 && p[1].from == 96 && !p[2].joins && p[2].at == 160,
        "a copy's next chunk continues it at ring position 64, copying from 96; another copy's after");
  const auto w2 = cal::waits(uses_of(c, p));
  check(w2 == std::vector<int>({-1, -1, -1}), "  nobody waits");
  // In a ring of 160 the third chunk wraps to 0 and waits for the first, whose readers read [0, 96).
  const auto p3 = cal::place(c, 160);
  const auto w3 = cal::waits(uses_of(c, p3));
  check(p3[2].at == 0 && w3[2] == 0, "  in a ring of 160 the other copy wraps to 0, waiting for the first chunk");
  // In a ring of 128 the second chunk would pass the end: first-in first-out at 0 instead, copying all it holds and
  // waiting for the first (its readers read what it overwrites).
  const auto p4 = cal::place(c, 128);
  const auto w4 = cal::waits(uses_of(c, p4));
  check(!p4[1].joins && p4[1].at == 0 && p4[1].from == 64 && w4[1] == 0,
        "  in a ring of 128 the second chunk does not fit after the first: at 0, all of it, after the first");
}

// Items that take whole stagings: item i's is staging[i].
std::vector<int> staging_waits(const std::vector<int>& staging) {
  std::vector<cal::Use> uses;
  for (int s : staging) uses.push_back(cal::staging_use(s));
  return cal::waits(uses);
}

void stagings() {
  // A QSA prompt pass: a layer an item, two slots in turn, two layers' copies ahead of the attention, each after the
  // layer that last held its slot.
  check(schedule(staging_waits({0, 1, 0, 1, 0}), true) == "0 1 | 2(0) | 3(1) | 4(2) | | ",
        "two slots in turn: two copies at once, then one a layer, after the slot's last reader");
  check(schedule(staging_waits({0, 0, 0}), true) == "0 | 1(0) | 2(1) | ", "  one slot: a copy at a time");
  check(schedule({}, true).empty() && schedule({}, false).empty(), "  nothing staged: nothing starts");
  // The fixed buffers: every staging's first copy at once, whatever is read before it; then each as its staging is
  // given back.  The same items in read order: staging 2 behind the second copy to staging 0.
  const std::vector<int> w = staging_waits({0, 1, 0, 2, 1, 2});
  check(schedule(w, false) == "0 1 3 | 2(0) | 4(1) | | 5(3) | | ", "fixed buffers: each staging's first copy at once");
  check(schedule(w, true) == "0 1 | 2(0) 3 | 4(1) | | 5(3) | | ", "  in read order, not");
}

void pieces() {
  check(cal::dma_cap(27.9e9, 150) == 4184832, "the cap at 27.9 GB/s (PCIe 4.0 x16) and 150 us: 4,184,832 bytes");
  check(cal::dma_cap(45.7e9, 150) == 6854912, "  at 45.7 GB/s (PCIe 5.0 x16): 6,854,912 bytes");
  check(cal::dma_cap(27.9e9, 0) == 0 && cal::dma_cap(0, 150) == 0, "  no cap without microseconds or a rate");
  check(cal::dma_cap(1e6, 150) == 65536, "  never under 64 KiB");
  check(cal::piece(16 << 20, 0) == size_t(16) << 20 && cal::piece(1000, 4184832) == 1000 &&
            cal::piece(18931712, 4184832) == 4184832,
        "pieces: whole without a cap or under it, else the cap");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  geometry();
  five070ti();
  lane_order();
  random_passes(/*read_order=*/true);
  random_passes(/*read_order=*/false);
  stagings();
  pieces();
  return flyx::test::finish("copy_calendar_test");
}
