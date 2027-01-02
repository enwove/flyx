// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/pass_ranges.h"

#include "backends/cuda/runtime/paged/intervals.h"

#include <algorithm>
#include <utility>

namespace flyx::cuda::paged {

void PassRanges::acquire(const StepPiece& piece, int step, int for_step) {
  ranges_.push_back({piece, step, for_step});
  try {
    if (piece.arena_offset != kNoArenaOffset) {
      table_.bind_arena_range(piece.object, piece.offset, piece.bytes, piece.arena_offset);
    } else {
      table_.acquire_device_range(piece.object, piece.offset, piece.bytes, &vmm_);
    }
  } catch (...) {
    ranges_.pop_back();
    throw;
  }
}

void PassRanges::let_go(const StepPiece& piece) {
  if (piece.arena_offset != kNoArenaOffset) {
    table_.unbind_arena_range(piece.object, piece.offset, piece.bytes, piece.arena_offset);
  } else {
    table_.release_device_range(piece.object, piece.offset, piece.bytes, &vmm_);
  }
}

std::optional<PassRanges::Range> PassRanges::release(const StepPiece& piece) {
  let_go(piece);
  if (piece.arena_offset != kNoArenaOffset) {
    // As ObjectTable::unbind_arena_range finds it: two uses of one weight may lie in different slots.
    const auto it = std::find_if(ranges_.rbegin(), ranges_.rend(), [&](const Range& r) {
      return r.piece.object == piece.object && r.piece.arena_offset == piece.arena_offset &&
             r.piece.offset == piece.offset && r.piece.bytes == piece.bytes;
    });
    if (it != ranges_.rend()) {
      const Range range = *it;
      ranges_.erase(std::next(it).base());
      return range;
    }
  }
  forget(piece);
  return std::nullopt;
}

// Takes one layer of the ranges over the piece's bytes off the list, the newest first, and keeps what is left of each.
void PassRanges::forget(const StepPiece& piece) {
  Intervals left{{piece.offset, piece.offset + piece.bytes}};
  for (size_t i = ranges_.size(); i-- > 0 && !left.empty();) {
    const Range range = ranges_[i];
    if (range.piece.object != piece.object) continue;
    const size_t begin = range.piece.offset, end = begin + range.piece.bytes;
    Intervals kept{{begin, end}};
    for (const auto& [from, to] : left) subtract_interval(kept, from, to);
    subtract_interval(left, begin, end);
    std::vector<Range> parts;
    for (const auto& [from, to] : kept) {
      parts.push_back(range);
      StepPiece& part = parts.back().piece;
      part.offset = from;
      part.bytes = to - from;
      if (part.arena_offset != kNoArenaOffset) part.arena_offset += from - begin;
    }
    const auto at = ranges_.erase(ranges_.begin() + ptrdiff_t(i));
    ranges_.insert(at, parts.begin(), parts.end());
  }
}

void PassRanges::release_since(size_t count) noexcept {
  while (ranges_.size() > count) {
    try {
      let_go(ranges_.back().piece);
    } catch (...) {
      // One bad entry must not strand the rest of the pass's ranges.
    }
    ranges_.pop_back();
  }
}

}  // namespace flyx::cuda::paged
