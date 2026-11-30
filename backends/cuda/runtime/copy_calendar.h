// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The copy ring's calendar (option copy_calendar): where a pass's chunks of copies in host memory go in the copy
// ring, what each item of the pass's stage order waits for, and which items the stage lane may start, in the order
// the attentions read them.  Host only: runtime/tiers.cpp applies it, tests/backends/cuda/copy_calendar_test.cpp
// checks it.
//
// The ring is four sub-rings of the same positions (K's codes, V's codes, K's grids, V's grids), so a chunk of
// positions [lo, hi) takes hi - lo of them in each, wherever it sits, and a view addressed by position (the home's
// addressing, back by the chunk's first position) reads it as the scan reads the home: the same words, the same bits.
// A copy's next chunk goes where its positions continue the chunk before it, so the positions the two share (the keys
// the scan's splits reach over a graph's span of totals) are in the ring once and copied once, and the chunks of such
// a run are one view.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace flyx::cuda::calendar {

constexpr size_t kAlign = 256;  // each sub-ring's start, as the buffers' parts were
constexpr int64_t kTile = 32;   // the scan reads whole 32-position tiles of codes: a chunk's first and its end

inline size_t round_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

// The sub-rings of `positions` positions (a multiple of kTile): codes `code_group` bytes every 16 positions, grids
// `grid` bytes a position, K's then V's of each, every one kAlign-aligned.  part[i] is sub-ring i's offset from the
// ring's start; bytes all four take.
struct Layout {
  int64_t positions = 0;
  size_t code_group = 0, grid = 0;
  size_t part[4] = {};
  size_t bytes = 0;
};

inline Layout layout(int64_t positions, size_t code_group, size_t grid) {
  Layout l;
  l.positions = positions;
  l.code_group = code_group;
  l.grid = grid;
  const size_t codes = round_up(size_t(positions / 16) * code_group, kAlign);
  const size_t grids = round_up(size_t(positions) * grid, kAlign);
  l.part[0] = 0;
  l.part[1] = codes;
  l.part[2] = 2 * codes;
  l.part[3] = 2 * codes + grids;
  l.bytes = 2 * codes + 2 * grids;
  return l;
}

// The most positions (a multiple of kTile) whose sub-rings fit `bytes`.
inline Layout fit(size_t bytes, size_t code_group, size_t grid) {
  const size_t per_tile = 2 * (size_t(kTile) / 16) * code_group + 2 * size_t(kTile) * grid;
  if (per_tile == 0 || bytes < 4 * kAlign) return layout(0, code_group, grid);
  int64_t p = int64_t((bytes - 4 * kAlign) / per_tile) * kTile;
  while (p > 0 && layout(p, code_group, grid).bytes > bytes) p -= kTile;
  // The alignment slack may hold a tile more.
  while (layout(p + kTile, code_group, grid).bytes <= bytes) p += kTile;
  return layout(p, code_group, grid);
}

// A chunk of a pass's stage order: positions [lo, hi) of copy `copy` (lo a multiple of kTile, hi rounded up to one;
// empty where hi <= lo).
struct Chunk {
  int copy = 0;
  int64_t lo = 0, hi = 0;
};

// Its place: ring position `at` holds position lo; `from` is the first position its own copy writes (those before it
// the chunk before wrote, `joins`: it continues that chunk's positions in the ring).
struct Place {
  int64_t at = 0, from = 0;
  bool joins = false;
};

// Places in a ring of `ring` positions for chunks in read order (none longer than the ring): a chunk of the same copy
// as the one before it, starting inside or at the end of that one's positions, continues them where that fits before
// the ring's end; any other first-in first-out, after the one before, at 0 where it would pass the ring's end.  An
// empty chunk takes no positions.
inline std::vector<Place> place(const std::vector<Chunk>& chunks, int64_t ring) {
  std::vector<Place> out(chunks.size());
  int64_t next = 0;
  for (size_t j = 0; j < chunks.size(); ++j) {
    const Chunk& c = chunks[j];
    const int64_t span = std::max<int64_t>(0, c.hi - c.lo);
    Place& p = out[j];
    p.from = c.lo;
    if (span > 0 && j > 0) {
      const Chunk& b = chunks[j - 1];
      const Place& q = out[j - 1];
      if (b.copy == c.copy && b.hi > b.lo && c.lo >= b.lo && c.lo <= b.hi && c.hi > b.hi) {
        const int64_t at = q.at + (c.lo - b.lo);
        if (at + span <= ring) {
          p.at = at;
          p.from = b.hi;
          p.joins = true;
          next = at + span;
          continue;
        }
      }
    }
    if (span > 0 && next + span > ring) next = 0;
    p.at = next;
    next += span;
  }
  return out;
}

// What an item of the stage lane reads and writes: ring positions (space 0) or a staging (space 1 + its index, [0,
// 1)).  Its readers read [begin, end); its own copy writes [write, end).  Empty (begin == end): nothing.
struct Use {
  int space = 0;
  int64_t begin = 0, end = 0, write = 0;
};

inline Use use_of(const Chunk& c, const Place& p) {
  const int64_t span = std::max<int64_t>(0, c.hi - c.lo);
  return {0, p.at, p.at + span, p.at + std::min(span, p.from - c.lo)};
}

// For each item in read order, the latest earlier item whose readers read what it writes (-1: none): the item's copy
// waits until that item is given back.  Readers give items back in read order on one stream, so that release follows
// every earlier reader of those positions.
inline std::vector<int> waits(const std::vector<Use>& uses) {
  std::vector<int> w(uses.size(), -1);
  for (size_t j = 0; j < uses.size(); ++j) {
    const Use& u = uses[j];
    if (u.end <= u.write) continue;
    for (size_t i = j; i-- > 0;) {
      const Use& v = uses[i];
      if (v.space == u.space && v.begin < u.end && u.write < v.end) {
        w[j] = int(i);
        break;
      }
    }
  }
  return w;
}

// The end of the items the lane may start in read order from `from` once items [0, released) are given back: up to
// the first whose wait is not yet given back (strictly in order: the lane never starts an item needed later before
// one needed sooner).
inline int startable(const std::vector<int>& waits, int from, int released) {
  int j = std::max(0, from);
  while (j < int(waits.size()) && waits[size_t(j)] < released) ++j;
  return j;
}

// A copy's chunks [begin, end) of an order's (their places and waits) read as groups of one scan each: a run of
// chunks that join the one before, each waiting only for items before the group's first (they all land however long
// the group's own reads take).  Each group's first chunk, in order.
inline std::vector<int> groups(const std::vector<Place>& places, const std::vector<int>& waits, int begin, int end) {
  std::vector<int> first;
  for (int j = begin; j < end; ++j)
    if (j == begin || !places[size_t(j)].joins || waits[size_t(j)] >= first.back()) first.push_back(j);
  return first;
}

// A copy of a lane split in pieces of at most `cap` bytes (0: none), each but the last a multiple of kAlign: the
// pieces' size (`bytes` itself where it is whole).
inline size_t piece(size_t bytes, size_t cap) {
  if (cap == 0 || bytes <= cap) return bytes;
  return std::max(kAlign, cap / kAlign * kAlign);
}

// The DMA cap for a lane of `bytes_per_s` (measured): what it moves in `us` microseconds (0: no cap), whole kAlign
// bytes, no less than 64 KiB (below that a copy's launch costs more than it moves).
inline size_t dma_cap(double bytes_per_s, int us) {
  if (us <= 0 || !(bytes_per_s > 0)) return 0;
  const double b = bytes_per_s * double(us) * 1e-6;
  return std::max<size_t>(size_t(64) << 10, size_t(b) / kAlign * kAlign);
}

}  // namespace flyx::cuda::calendar
