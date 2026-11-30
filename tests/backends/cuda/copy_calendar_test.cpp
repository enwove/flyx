// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The copy ring's calendar (backends/cuda/runtime/copy_calendar.h, option copy_calendar): the ring's positions in the
// bytes four fixed buffers took; chunks placed in read order, a copy's next chunk continuing its positions (those the
// two share once in the ring), the others first-in first-out; each item of a pass's stage order waiting for the last
// earlier one whose readers read what it writes; the lane starting items strictly in read order; groups of chunks read
// by one scan.  Checked against a brute-force ring that tags every position with the copy and position it holds over
// random passes (every chunk's reader finds its own positions there, no deadlock), and on the RTX 5070 Ti's 1M layout
// (Inkling-2-Mini, 4 of 8 copies in host memory) at 300K and 900K.
#include "backends/cuda/runtime/copy_calendar.h"
#include "tests/common/check.h"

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
// items strictly in read order as the calendar allows (a chunk writes [from, hi) at its place); the reader takes
// items in order once started (a group's chunks at once, all of them started) and checks every position of each
// chunk holds its own copy's, then gives them back.  Every item must start (no deadlock) and every read hold.
void random_passes() {
  std::mt19937 rng(1234);
  bool reads_hold = true, all_started = true, in_ring = true, groups_ok = true;
  int joined = 0, grouped = 0;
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
    // The reader's units: a staging alone; a copy's chunks in groups (cal::groups over its run of chunks).
    std::vector<std::pair<size_t, size_t>> units;  // [first, end) of items read together
    for (size_t j = 0; j < n;) {
      if (staging[j] >= 0) {
        units.push_back({j, j + 1});
        ++j;
        continue;
      }
      size_t e = j;
      while (e < n && staging[e] < 0 && chunks[e].copy == chunks[j].copy) ++e;
      const auto g = cal::groups(places, w, int(j), int(e));
      for (size_t q = 0; q < g.size(); ++q)
        units.push_back({size_t(g[q]), q + 1 < g.size() ? size_t(g[q + 1]) : e});
      grouped += int(e - j) - int(g.size());
      j = e;
    }
    std::vector<std::pair<int, int64_t>> tag(size_t(ring), {INT32_MIN, -1});
    std::vector<std::pair<int, int>> slot_tag(3, {INT32_MIN, -1});
    size_t started = 0, released = 0;
    auto start_more = [&] {
      const size_t to = size_t(cal::startable(w, int(started), int(released)));
      for (size_t j = started; j < to; ++j) {
        if (staging[j] >= 0) {
          slot_tag[size_t(staging[j])] = {chunks[j].copy, int(j)};
          continue;
        }
        const cal::Chunk& c = chunks[j];
        for (int64_t x = places[j].from; x < c.hi; ++x) tag[size_t(places[j].at + (x - c.lo))] = {c.copy, x};
      }
      started = std::max(started, to);
    };
    start_more();
    for (const auto& [first, end] : units) {
      if (started < end) {
        all_started = false;
        break;
      }
      for (size_t j = first; j < end; ++j) {
        if (staging[j] >= 0) {
          reads_hold = reads_hold && slot_tag[size_t(staging[j])] == std::make_pair(chunks[j].copy, int(j));
          continue;
        }
        const cal::Chunk& c = chunks[j];
        for (int64_t x = c.lo; x < c.hi; ++x)
          reads_hold = reads_hold && tag[size_t(places[j].at + (x - c.lo))] == std::make_pair(c.copy, x);
        if (j > first) groups_ok = groups_ok && places[j].joins;  // one view: positions continuing in the ring
      }
      released = end;
      start_more();
    }
  }
  check(in_ring, "random passes: every chunk inside the ring at a whole tile");
  check(all_started, "random passes: every item starts before its reader needs it (no deadlock), groups included");
  check(reads_hold, "random passes: every chunk's reader finds its own copy's positions, shared ones included");
  check(groups_ok && joined > 0 && grouped > 0,
        "random passes: chunks joined (" + std::to_string(joined) + ") and read in groups of one view (" +
            std::to_string(grouped) + " fewer scans)");
}

void lane_order() {
  // A copy's 4 chunks in a ring of 3 (chunk 3 waits for chunk 0), then a staging used once: the staging waits for no
  // one but starts only after chunk 3 (strictly in order), and chunk 3 only once chunk 0 is given back.
  const std::vector<cal::Use> uses = {{0, 0, 32, 0}, {0, 32, 64, 32}, {0, 64, 96, 64}, {0, 0, 32, 0}, {1, 0, 1, 0}};
  const auto w = cal::waits(uses);
  check(w == std::vector<int>({-1, -1, -1, 0, -1}), "a ring of 3 chunks: the 4th waits for the 1st");
  check(cal::startable(w, 0, 0) == 3 && cal::startable(w, 3, 1) == 5,
        "the lane: 3 at once; the staging waits behind the 4th chunk, both once the 1st is given back");
  // Two chunks of one copy sharing positions [64, 96): the second continues the first in the ring and copies only
  // what it adds; its readers' positions overlap the first's, its copy does not, so it waits for no one.
  const std::vector<cal::Chunk> c = {{0, 0, 96}, {0, 64, 160}, {1, 0, 64}};
  const auto p = cal::place(c, 256);
  check(p[1].joins && p[1].at == 64 && p[1].from == 96 && !p[2].joins && p[2].at == 160,
        "a copy's next chunk continues it at ring position 64, copying from 96; another copy's after");
  const auto w2 = cal::waits(uses_of(c, p));
  check(w2 == std::vector<int>({-1, -1, -1}) && cal::groups(p, w2, 0, 2) == std::vector<int>({0}),
        "  nobody waits; the two read as one group");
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
  random_passes();
  pieces();
  return flyx::test::finish("copy_calendar_test");
}
