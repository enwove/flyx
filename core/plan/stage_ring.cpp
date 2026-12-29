// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/stage_ring.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/plan/piece_fifo.h"

namespace flyx::plan {
namespace {

using interfaces::ResourceManifest;

// What a pass puts in the ring, in order.  Which pieces are gone when one goes in depends only on the order of events,
// so it is recorded once, whatever the ring's size.
struct RingSchedule {
  struct Entry {
    uint64_t bytes;  // aligned
    size_t oldest;   // the oldest entry still in the ring when this one goes in (its own index: none)
  };
  std::vector<Entry> entries;
  uint64_t peak_bytes = 0;  // the most held at once
};

// Replays the pass as StepExecutor runs it: the ring has `slots` pull batches, and slot s completes before step s's
// next stage (s >= 0, slot_for(s) reclaims slot_for(s - slots)).
class ScheduleReplay {
 public:
  ScheduleReplay(const ResourceManifest& m, int64_t slots, uint64_t align)
      : align_(align), pending_(m), pulled_(static_cast<size_t>(slots)) {}

  RingSchedule run(const WalkResult& r, int ahead) {
    stage(r.stage_before_first);
    pull(r.pull_before_first, slot_for(-1));
    for (size_t s = 0; s < r.steps.size(); ++s) {
      // Reclaim the batch whose H2D pull finishes for step s (issuer = s - pull_ahead), leaving only the
      // stage_ahead unpulled batches plus pull_ahead in-flight pulls in the ring rather than waiting for slot reuse.
      const int64_t done_issuer = int64_t(s) - int64_t(ahead);
      if (done_issuer >= -1) reclaim(slot_for(done_issuer));
      stage(r.steps[s].stage);
      pull(r.steps[s].pull_for_next, slot_for(int64_t(s)));
    }
    return std::move(out_);
  }

 private:
  size_t slot_for(int64_t issuer) const {
    const int64_t slots = int64_t(pulled_.size()), s = issuer % slots;
    return size_t(s < 0 ? s + slots : s);
  }

  void stage(const std::vector<Piece>& pieces) {
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      const uint64_t bytes = (p.bytes + align_ - 1) / align_ * align_;
      pending_.push(p, int(out_.entries.size()));
      out_.entries.push_back({bytes, oldest_});
      released_.push_back(0);
      held_ += bytes;
      out_.peak_bytes = std::max(out_.peak_bytes, held_);
    }
  }

  void pull(const std::vector<Piece>& pieces, size_t slot) {
    if (pending_.empty()) return;
    for (const Piece& p : pieces) {
      if (p.bytes == 0) continue;
      if (const int id = pending_.pop(p); id >= 0) pulled_[slot].push_back(id);
    }
  }

  // The pulls of `slot` are done: their entries are free, and the ring's front moves past every free one.
  void reclaim(size_t slot) {
    for (const int id : pulled_[slot]) released_[size_t(id)] = 1;
    pulled_[slot].clear();
    for (; oldest_ < out_.entries.size() && released_[oldest_] != 0; ++oldest_) held_ -= out_.entries[oldest_].bytes;
  }

  const uint64_t align_;
  PieceFifo pending_;                     // staged, not yet pulled
  std::vector<std::vector<int>> pulled_;  // per slot, the entries its pull reads
  std::vector<uint8_t> released_;         // per entry
  size_t oldest_ = 0;
  uint64_t held_ = 0;
  RingSchedule out_;
};

// Whether every entry of the schedule finds its place in a ring of `capacity` bytes without waiting: each contiguous,
// after the one before it or at the start, clear of those still held.  `offsets` is scratch.
bool ring_fits(const RingSchedule& schedule, uint64_t capacity, std::vector<uint64_t>& offsets) {
  uint64_t tail = 0;
  for (size_t i = 0; i < schedule.entries.size(); ++i) {
    const auto [bytes, oldest] = schedule.entries[i];
    if (oldest == i) tail = 0;
    const uint64_t head = oldest == i ? 0 : offsets[oldest];
    if (tail < head) {
      if (head - tail < bytes) return false;
    } else if (capacity - tail < bytes) {
      if (head < bytes) return false;
      tail = 0;
    }
    offsets[i] = tail;
    tail += bytes;
  }
  return true;
}

}  // namespace

uint64_t compute_stage_ring_bytes(const ResourceManifest& m, const WalkResult& r, int pull_ahead,
                                  uint64_t max_stage_piece_bytes) {
  if (max_stage_piece_bytes == 0) return 0;
  const uint64_t align = max_stage_piece_bytes >= 256 ? 256 : 1;
  // The executor's ring holds pull_ahead + 1 slots, and load_plan refuses a depth past the step count. Every depth at
  // or past the step count emits the same lists (each pull before the pass, every crossable run merged), so a deeper
  // walk is sized as that depth; at INT_MAX, pull_ahead + 1 would overflow.
  const int ahead = int(std::min<int64_t>(std::max(1, pull_ahead), std::max<int64_t>(1, int64_t(r.steps.size()))));
  const int64_t slots = int64_t(ahead) + 1;
  const RingSchedule schedule = ScheduleReplay(m, slots, align).run(r, ahead);
  std::vector<uint64_t> offsets(schedule.entries.size());
  const auto fits = [&](uint64_t capacity) { return ring_fits(schedule, capacity, offsets); };

  const uint64_t largest = (max_stage_piece_bytes + align - 1) / align * align;
  const uint64_t least = std::max(uint64_t(slots) * largest, schedule.peak_bytes);
  if (fits(least)) return least;
  uint64_t most = std::max(least, schedule.peak_bytes + 2 * largest);
  while (!fits(most)) most *= 2;
  uint64_t lo = least / align, hi = (most + align - 1) / align;
  while (lo < hi) {
    const uint64_t mid = lo + (hi - lo) / 2;
    if (fits(mid * align)) hi = mid;
    else lo = mid + 1;
  }
  if (!fits(hi * align)) {
    throw std::logic_error("compute_stage_ring_bytes: binary search result (" + std::to_string(hi * align) +
                           " B) does not fit ring schedule");
  }
  return hi * align;
}

uint64_t kept_stage_ring_bytes(uint64_t need, uint64_t held) {
  if (need == 0 || held == 0) return need;
  if (held >= need && held / 2 <= need) return held;
  constexpr uint64_t kAlign = 256;  // compute_stage_ring_bytes' piece alignment
  const uint64_t slack = need / 8;
  if (need > std::numeric_limits<uint64_t>::max() - slack - kAlign) return need;
  return (need + slack + kAlign - 1) / kAlign * kAlign;
}

}  // namespace flyx::plan
