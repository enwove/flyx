// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How a pass's evictions leave the device, in plain C++ (tested without a GPU:
// tests/backends/cuda/runtime/paged/evict_schedule_test.cpp).
//
// A prompt pass overwrites slot bytes that still hold weights whose only copy is on the device (EvictClobber): they
// leave for host memory while the pass runs.  Each takes the first step of the pass that writes into the bytes its
// object holds (set_first_write_steps, from the pass's translated writes).  Their D2H copies go in segments of at
// least min_segment_bytes (one event each), each to one host tier:
//   - pinned: a direct D2H into the object's pinned host span, when the pinned pool has room for it;
//   - pageable: staged into pinned memory before copying into the object's pageable span.
// A segment's fence step is the earliest first write of its items, and the segments leave in that order: the bytes the
// pass writes first are copied out first.  The segments in flight, and who waits for them: evictions.h.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

#include "backends/cuda/runtime/paged/span_overlap.h"

namespace flyx::cuda::paged {

enum class EvictTier : uint8_t { pinned, pageable };

inline constexpr size_t kEvictMinSegmentBytes = size_t(64) << 20;

// One eviction: the slot bytes its object holds, which the pass's steps overwrite.
struct EvictClobber {
  int object_id = -1;
  size_t slot_offset = 0;
  size_t slot_bytes = 0;
  int first_write_step = 0;
  EvictTier dst_tier = EvictTier::pinned;
};

struct EvictRun {
  size_t lo = 0;
  size_t hi = 0;
};

struct EvictSegment {
  size_t lo = 0;  // the lowest item byte
  size_t hi = 0;  // past the highest item byte
  int fence_step = 0;  // the earliest first write of its items
  EvictTier dst_tier = EvictTier::pinned;
  size_t bytes = 0;  // the items' bytes
  std::vector<EvictClobber> items;
  std::vector<EvictRun> runs;  // the items' ranges, sorted and merged: what the segment reads (gaps are not evicted)
};

struct EvictGroupingParams {
  size_t min_segment_bytes = kEvictMinSegmentBytes;
};

namespace evict_detail {

inline void finish_segment(EvictSegment* seg) {
  std::vector<EvictRun> ranges;
  ranges.reserve(seg->items.size());
  seg->fence_step = std::numeric_limits<int>::max();
  seg->bytes = 0;
  for (const EvictClobber& c : seg->items) {
    ranges.push_back({c.slot_offset, c.slot_offset + c.slot_bytes});
    seg->fence_step = std::min(seg->fence_step, c.first_write_step);
    seg->bytes += c.slot_bytes;
  }
  std::sort(ranges.begin(), ranges.end(), [](const EvictRun& a, const EvictRun& b) { return a.lo < b.lo; });
  seg->runs.clear();
  for (const EvictRun& r : ranges) {
    if (!seg->runs.empty() && r.lo <= seg->runs.back().hi) {
      seg->runs.back().hi = std::max(seg->runs.back().hi, r.hi);
    } else {
      seg->runs.push_back(r);
    }
  }
  seg->lo = seg->runs.empty() ? 0 : seg->runs.front().lo;
  seg->hi = seg->runs.empty() ? 0 : seg->runs.back().hi;
}

inline bool clobber_order(const EvictClobber& a, const EvictClobber& b) {
  return std::tie(a.first_write_step, a.slot_offset, a.object_id) <
         std::tie(b.first_write_step, b.slot_offset, b.object_id);
}

}  // namespace evict_detail

// Decision 3's route: the evictions, earliest first write first, go pinned while the pinned pool's room holds them
// (an item that does not fit goes pageable and a later smaller one may still fit); the rest go through the pageable
// ring.  Returns the pinned bytes given out.
inline size_t assign_evict_tiers(std::vector<EvictClobber>* clobbers, size_t pinned_room_bytes) {
  std::vector<size_t> order(clobbers->size());
  std::iota(order.begin(), order.end(), size_t(0));
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return evict_detail::clobber_order((*clobbers)[a], (*clobbers)[b]);
  });
  size_t used = 0;
  for (size_t i : order) {
    EvictClobber& c = (*clobbers)[i];
    if (c.slot_bytes <= pinned_room_bytes - used) {
      c.dst_tier = EvictTier::pinned;
      used += c.slot_bytes;
    } else {
      c.dst_tier = EvictTier::pageable;
    }
  }
  return used;
}

// The evictions of `clobbers` in segments: per tier, in (first_write_step, slot_offset) order, each segment closed once
// it holds min_segment_bytes; a tier's last remainder below that joins the segment before it (its fence stays that
// segment's, which is no later than any of the remainder's writes).  Ordered by (fence_step, tier, lo).
inline std::vector<EvictSegment> build_evict_segments(const std::vector<EvictClobber>& clobbers,
                                                      const EvictGroupingParams& params = {}) {
  std::vector<EvictSegment> out;
  for (const EvictTier tier : {EvictTier::pinned, EvictTier::pageable}) {
    std::vector<EvictClobber> items;
    for (const EvictClobber& c : clobbers) {
      if (c.slot_bytes > 0 && c.dst_tier == tier) items.push_back(c);
    }
    std::sort(items.begin(), items.end(), evict_detail::clobber_order);
    std::vector<EvictSegment> tier_segments;
    EvictSegment open;
    open.dst_tier = tier;
    size_t open_bytes = 0;
    for (const EvictClobber& c : items) {
      open.items.push_back(c);
      open_bytes += c.slot_bytes;
      if (open_bytes >= params.min_segment_bytes) {
        tier_segments.push_back(std::move(open));
        open = EvictSegment{};
        open.dst_tier = tier;
        open_bytes = 0;
      }
    }
    if (!open.items.empty()) {
      if (!tier_segments.empty()) {
        auto& last = tier_segments.back().items;
        last.insert(last.end(), open.items.begin(), open.items.end());
      } else {
        tier_segments.push_back(std::move(open));
      }
    }
    for (EvictSegment& seg : tier_segments) {
      evict_detail::finish_segment(&seg);
      out.push_back(std::move(seg));
    }
  }
  std::sort(out.begin(), out.end(), [](const EvictSegment& a, const EvictSegment& b) {
    return std::tie(a.fence_step, a.dst_tier, a.lo) < std::tie(b.fence_step, b.dst_tier, b.lo);
  });
  return out;
}

// The segments' runs, for the overlap queries a pass's writes make.
class EvictFenceIndex {
 public:
  EvictFenceIndex() = default;
  explicit EvictFenceIndex(const std::vector<EvictSegment>& segments) {
    for (size_t s = 0; s < segments.size(); ++s) {
      for (const EvictRun& r : segments[s].runs) runs_.push_back({r.lo, r.hi, s});
    }
    std::sort(runs_.begin(), runs_.end(), [](const Run& a, const Run& b) { return a.lo < b.lo; });
    max_hi_.resize(runs_.size());
    size_t m = 0;
    for (size_t i = 0; i < runs_.size(); ++i) max_hi_[i] = m = std::max(m, runs_[i].hi);
  }

  // The segments whose evicted bytes meet [lo, hi), ascending, each once.
  std::vector<size_t> overlapping(size_t lo, size_t hi) const {
    std::vector<size_t> out;
    if (lo >= hi) return out;
    // Runs starting before hi; walk back while some run at or before i may still reach past lo.
    auto end = std::lower_bound(runs_.begin(), runs_.end(), hi, [](const Run& r, size_t v) { return r.lo < v; });
    for (size_t i = size_t(end - runs_.begin()); i-- > 0;) {
      if (max_hi_[i] <= lo) break;
      if (runs_[i].hi > lo) out.push_back(runs_[i].segment);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
  }

 private:
  struct Run {
    size_t lo, hi, segment;
  };
  std::vector<Run> runs_;
  std::vector<size_t> max_hi_;  // the largest hi of runs_[0..i]
};

// Gives each eviction the first step of the pass that writes into its slot bytes (`writes`: the pass's writes into the
// arena, each of at least a byte, with its step), and `unwritten_step` (past the pass's last step) where none does:
// an eviction in no step's way, behind the others.
inline void set_first_write_steps(std::vector<EvictClobber>* clobbers, const std::vector<StepSpan>& writes,
                                  int unwritten_step) {
  // max_overlapping_step on negated steps: the greatest of them is the earliest step.
  std::vector<StepSpan> negated = writes;
  for (StepSpan& w : negated) w.step = -w.step;
  std::vector<SpanRange> slots;
  slots.reserve(clobbers->size());
  for (const EvictClobber& c : *clobbers) slots.push_back({c.slot_offset, c.slot_offset + c.slot_bytes});
  const std::vector<int> earliest = max_overlapping_step(negated, slots, -unwritten_step);
  for (size_t i = 0; i < clobbers->size(); ++i) (*clobbers)[i].first_write_step = -earliest[i];
}

}  // namespace flyx::cuda::paged
