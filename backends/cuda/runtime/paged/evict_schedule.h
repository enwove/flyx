// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// How a pass's evictions leave the device, in plain C++ (tested without a GPU:
// tests/backends/cuda/runtime/paged/evict_schedule_test.cpp).
//
// A pass's plan lists the slot bytes its steps clobber (EvictClobber); the ones still holding an object that must live
// on in host memory are evictions.  Their D2H copies go in segments of at least min_segment_bytes (one event each),
// each to one host tier:
//   - pinned: a direct D2H into the object's pinned host span, when the pinned pool has room for it;
//   - pageable: through a ring of slot_count x slot_bytes pinned staging slots (4 x 16 MiB), each chunk a D2H into a
//     slot and then a CPU copy from the slot into the object's pageable span (PageableD2hRingState).
// A segment's fence step is the earliest first write of its items: every write into its bytes, from that step on, waits
// for the segment's event, so no item is overwritten before its bytes have left.  validate_evict_fences checks a
// translated pass against that: a step's write into an evicted range before its segment's fence, a preload into one
// that does not wait for it, a read of an evicted object's host copy that does not wait for it.  EvictFenceTracker
// keeps the segments in flight across passes (each pass arms its own; a completion is matched to its pass).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

enum class EvictTier : uint8_t { pinned, pageable };

inline constexpr size_t kEvictMinSegmentBytes = size_t(64) << 20;

// One range of slot bytes a pass's steps overwrite (core's clobbers): an eviction when its object must be saved first.
struct EvictClobber {
  int object_id = -1;
  size_t slot_offset = 0;
  size_t slot_bytes = 0;
  int first_write_step = 0;
  bool is_evict = false;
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

inline bool overlaps(size_t a_lo, size_t a_hi, size_t b_lo, size_t b_hi) { return a_lo < b_hi && b_lo < a_hi; }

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
  std::vector<size_t> order;
  for (size_t i = 0; i < clobbers->size(); ++i) {
    if ((*clobbers)[i].is_evict) order.push_back(i);
  }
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
      if (c.is_evict && c.slot_bytes > 0 && c.dst_tier == tier) items.push_back(c);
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

// The segments' runs and objects, for the overlap queries a pass's translation and its preloads make.
class EvictFenceIndex {
 public:
  EvictFenceIndex() = default;
  explicit EvictFenceIndex(const std::vector<EvictSegment>& segments) {
    for (size_t s = 0; s < segments.size(); ++s) {
      for (const EvictRun& r : segments[s].runs) runs_.push_back({r.lo, r.hi, s});
      for (const EvictClobber& c : segments[s].items) object_segment_.emplace(c.object_id, s);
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

  // The segment evicting `object_id` (the first when a pass lists it more than once).
  std::optional<size_t> segment_of(int object_id) const {
    const auto it = object_segment_.find(object_id);
    if (it == object_segment_.end()) return std::nullopt;
    return it->second;
  }

 private:
  struct Run {
    size_t lo, hi, segment;
  };
  std::vector<Run> runs_;
  std::vector<size_t> max_hi_;  // the largest hi of runs_[0..i]
  std::unordered_map<int, size_t> object_segment_;  // emplace keeps the first
};

enum class EvictAccessKind : uint8_t {
  step_write,     // a step's kernel or copy writing arena bytes (ordered by the step's fence waits)
  preload_write,  // an asynchronous preload into arena bytes (prepare_tail_decode_preload): not ordered by steps
  host_read,      // a read of an object's host copy (a pending host-valid lookup)
};

struct EvictAccess {
  EvictAccessKind kind = EvictAccessKind::step_write;
  int step = 0;
  size_t lo = 0;
  size_t hi = 0;
  int object_id = -1;  // host_read: whose host copy
  std::vector<size_t> waited_segments;  // the segment events it waits on explicitly
};

enum class EvictFenceError : uint8_t {
  write_before_fence,    // a step write into a segment's bytes before its fence step, not waiting on it
  preload_not_waited,    // a preload into a segment's bytes that does not wait on it
  host_read_not_waited,  // a read of an evicted object's host copy that does not wait on its segment
  item_before_fence,     // a segment item first written before the segment's fence (a malformed segment)
  segments_overlap,      // two segments evicting the same bytes
};

struct EvictFenceViolation {
  static constexpr size_t kNone = std::numeric_limits<size_t>::max();
  EvictFenceError error = EvictFenceError::write_before_fence;
  size_t access_index = kNone;
  size_t segment_index = kNone;
  int step = 0;
  size_t lo = 0;
  size_t hi = 0;
  int object_id = -1;
};

inline bool evict_waits_on(const EvictAccess& a, size_t segment) {
  return std::find(a.waited_segments.begin(), a.waited_segments.end(), segment) != a.waited_segments.end();
}

// Translate-time check of a pass's accesses against its segments.  Empty when the pass is safe.
inline std::vector<EvictFenceViolation> validate_evict_fences(const std::vector<EvictSegment>& segments,
                                                              const std::vector<EvictAccess>& accesses) {
  std::vector<EvictFenceViolation> out;
  for (size_t s = 0; s < segments.size(); ++s) {
    for (const EvictClobber& c : segments[s].items) {
      if (c.first_write_step < segments[s].fence_step) {
        out.push_back({EvictFenceError::item_before_fence, EvictFenceViolation::kNone, s, c.first_write_step,
                       c.slot_offset, c.slot_offset + c.slot_bytes, c.object_id});
      }
    }
    for (size_t t = s + 1; t < segments.size(); ++t) {
      if (!evict_detail::overlaps(segments[s].lo, segments[s].hi, segments[t].lo, segments[t].hi)) continue;
      for (const EvictRun& a : segments[s].runs) {
        for (const EvictRun& b : segments[t].runs) {
          if (evict_detail::overlaps(a.lo, a.hi, b.lo, b.hi)) {
            out.push_back({EvictFenceError::segments_overlap, EvictFenceViolation::kNone, t, segments[t].fence_step,
                           std::max(a.lo, b.lo), std::min(a.hi, b.hi), -1});
          }
        }
      }
    }
  }
  const EvictFenceIndex index(segments);
  for (size_t i = 0; i < accesses.size(); ++i) {
    const EvictAccess& a = accesses[i];
    if (a.kind == EvictAccessKind::host_read) {
      for (size_t s = 0; s < segments.size(); ++s) {
        bool evicts = false;
        for (const EvictClobber& c : segments[s].items) evicts = evicts || c.object_id == a.object_id;
        if (evicts && !evict_waits_on(a, s)) {
          out.push_back({EvictFenceError::host_read_not_waited, i, s, a.step, a.lo, a.hi, a.object_id});
        }
      }
      continue;
    }
    for (size_t s : index.overlapping(a.lo, a.hi)) {
      if (evict_waits_on(a, s)) continue;
      if (a.kind == EvictAccessKind::preload_write) {
        out.push_back({EvictFenceError::preload_not_waited, i, s, a.step, a.lo, a.hi, a.object_id});
      } else if (a.step < segments[s].fence_step) {
        out.push_back({EvictFenceError::write_before_fence, i, s, a.step, a.lo, a.hi, a.object_id});
      }
    }
  }
  return out;
}

struct EvictSegmentRef {
  uint64_t epoch = 0;
  size_t index = 0;
  bool operator==(const EvictSegmentRef& o) const { return epoch == o.epoch && index == o.index; }
};

// The segments in flight across passes.  Each pass arms its segments under a new epoch; a segment stays pending until
// its event is seen complete (complete({epoch, index})).  A completion of an unknown or already completed segment is
// refused, so a stale event from an earlier pass cannot retire a later pass's segment.  An armed pass is dropped once
// every segment of it completed.
class EvictFenceTracker {
 public:
  uint64_t arm(std::vector<EvictSegment> segments) {
    const uint64_t epoch = ++last_epoch_;
    if (segments.empty()) return epoch;
    Armed armed;
    armed.epoch = epoch;
    armed.index = EvictFenceIndex(segments);
    armed.done.assign(segments.size(), false);
    armed.pending = segments.size();
    armed.segments = std::move(segments);
    armed_.push_back(std::move(armed));
    return epoch;
  }

  bool complete(EvictSegmentRef ref) {
    for (auto it = armed_.begin(); it != armed_.end(); ++it) {
      if (it->epoch != ref.epoch) continue;
      if (ref.index >= it->done.size() || it->done[ref.index]) return false;
      it->done[ref.index] = true;
      if (--it->pending == 0) armed_.erase(it);
      return true;
    }
    return false;
  }

  // The pending segments holding `object_id`'s host copy back (oldest pass first): a read of that copy waits on all.
  std::vector<EvictSegmentRef> pending_for_object(int object_id) const {
    std::vector<EvictSegmentRef> out;
    for (const Armed& a : armed_) {
      for (size_t s = 0; s < a.segments.size(); ++s) {
        if (a.done[s]) continue;
        for (const EvictClobber& c : a.segments[s].items) {
          if (c.object_id == object_id) {
            out.push_back({a.epoch, s});
            break;
          }
        }
      }
    }
    return out;
  }

  // The pending segments reading bytes of [lo, hi): a write there (a preload) waits on all.
  std::vector<EvictSegmentRef> pending_overlapping(size_t lo, size_t hi) const {
    std::vector<EvictSegmentRef> out;
    for (const Armed& a : armed_) {
      for (size_t s : a.index.overlapping(lo, hi)) {
        if (!a.done[s]) out.push_back({a.epoch, s});
      }
    }
    return out;
  }

  size_t pending_count() const {
    size_t n = 0;
    for (const Armed& a : armed_) n += a.pending;
    return n;
  }
  size_t armed_passes() const { return armed_.size(); }
  uint64_t last_epoch() const { return last_epoch_; }

 private:
  struct Armed {
    uint64_t epoch = 0;
    std::vector<EvictSegment> segments;
    EvictFenceIndex index;
    std::vector<bool> done;
    size_t pending = 0;
  };
  std::deque<Armed> armed_;
  uint64_t last_epoch_ = 0;
};

// ---- Decision 3's pageable ring ----

enum class D2hSlotState : uint8_t { free, d2h_inflight, cpu_copy_pending };
enum class D2hJobState : uint8_t { unknown, queued, in_flight, done, aborted };

struct PageableD2hRingParams {
  size_t slot_count = 4;
  size_t slot_bytes = size_t(16) << 20;
};

// One chunk in a staging slot: bytes [job_offset, job_offset + bytes) of its job (an object's eviction), staged at
// slot * slot_bytes.  `aborted`: its job was aborted, so its CPU copy may be skipped (finish_cpu_copy still frees it).
struct D2hRingChunk {
  size_t slot = 0;
  uint64_t job = 0;
  int64_t tag = -1;
  size_t job_offset = 0;
  size_t bytes = 0;
  uint64_t seq = 0;  // issue order
  bool aborted = false;
};

// The state of the ring of pinned staging slots a pageable eviction goes through; the caller does the copies.  Slots
// are taken in ring order (0, 1, ..., n-1, 0, ...): a chunk is issued into the next slot once that slot is free.
//   free -> d2h_inflight      issue_next(): the caller copies the chunk's device bytes into the slot and records its event
//   d2h_inflight -> cpu_copy_pending
//                             poll_d2h(event_done): in issue order (one copy stream), up to the first event not done
//   cpu_copy_pending -> free  finish_cpu_copy(slot): the caller copied the slot into the job's pageable bytes
// An aborted job issues no more chunks; its chunks in flight still finish their D2H (the device is writing the slot)
// and then free the slot without a CPU copy, and its chunks waiting for a CPU copy are flagged aborted.  Nothing waits
// on anything but an earlier slot, so a ring that is not drained can always make progress.
class PageableD2hRingState {
 public:
  explicit PageableD2hRingState(PageableD2hRingParams params = {})
      : params_(params), slots_(std::max<size_t>(params.slot_count, 1)) {
    if (params_.slot_count == 0) params_.slot_count = 1;
    if (params_.slot_bytes == 0) params_.slot_bytes = 1;
  }

  size_t slot_count() const { return params_.slot_count; }
  size_t slot_bytes() const { return params_.slot_bytes; }
  size_t slot_offset(size_t slot) const { return slot * params_.slot_bytes; }

  // A job of `bytes`, in ceil(bytes / slot_bytes) chunks.  An empty job is done at once.  Ids start at 1.
  uint64_t enqueue(size_t bytes, int64_t tag = -1) {
    const uint64_t id = ++last_job_;
    Job job;
    job.bytes = bytes;
    job.tag = tag;
    job.chunks = (bytes + params_.slot_bytes - 1) / params_.slot_bytes;
    if (job.chunks == 0) {
      job.state = D2hJobState::done;
      completed_.push_back(id);
    } else {
      queue_.push_back(id);
    }
    jobs_.emplace(id, job);
    return id;
  }

  // The next chunk into the next slot, when that slot is free and a chunk is queued.
  std::optional<D2hRingChunk> issue_next() {
    while (!queue_.empty() && jobs_.at(queue_.front()).issued_bytes >= jobs_.at(queue_.front()).bytes) {
      queue_.pop_front();
    }
    if (queue_.empty()) return std::nullopt;
    Slot& slot = slots_[next_slot_];
    if (slot.state != D2hSlotState::free) return std::nullopt;
    const uint64_t id = queue_.front();
    Job& job = jobs_.at(id);
    D2hRingChunk chunk;
    chunk.slot = next_slot_;
    chunk.job = id;
    chunk.tag = job.tag;
    chunk.job_offset = job.issued_bytes;
    chunk.bytes = std::min(params_.slot_bytes, job.bytes - job.issued_bytes);
    chunk.seq = ++last_seq_;
    job.issued_bytes += chunk.bytes;
    ++job.held_slots;
    job.state = D2hJobState::in_flight;
    if (job.issued_bytes >= job.bytes) queue_.pop_front();
    slot.state = D2hSlotState::d2h_inflight;
    slot.chunk = chunk;
    inflight_.push_back(next_slot_);
    next_slot_ = (next_slot_ + 1) % params_.slot_count;
    return chunk;
  }

  // Moves the in-flight chunks whose events are done, in issue order, stopping at the first that is not.  A chunk of
  // an aborted job frees its slot at once.  Returns how many moved.
  size_t poll_d2h(const std::function<bool(const D2hRingChunk&)>& event_done) {
    size_t moved = 0;
    while (!inflight_.empty()) {
      Slot& slot = slots_[inflight_.front()];
      if (!event_done(slot.chunk)) break;
      const size_t index = inflight_.front();
      inflight_.pop_front();
      ++moved;
      if (jobs_.at(slot.chunk.job).state == D2hJobState::aborted) {
        release(index);
      } else {
        slot.state = D2hSlotState::cpu_copy_pending;
        cpu_pending_.push_back(index);
      }
    }
    return moved;
  }

  // The oldest chunk waiting for its CPU copy.
  std::optional<D2hRingChunk> next_cpu_copy() const {
    if (cpu_pending_.empty()) return std::nullopt;
    D2hRingChunk chunk = slots_[cpu_pending_.front()].chunk;
    chunk.aborted = jobs_.at(chunk.job).state == D2hJobState::aborted;
    return chunk;
  }

  // The CPU copy out of `slot` is done (or skipped for an aborted job): the slot is free again.  False when the slot
  // was not waiting for one.
  bool finish_cpu_copy(size_t slot) {
    if (slot >= slots_.size() || slots_[slot].state != D2hSlotState::cpu_copy_pending) return false;
    cpu_pending_.erase(std::find(cpu_pending_.begin(), cpu_pending_.end(), slot));
    Job& job = jobs_.at(slots_[slot].chunk.job);
    if (job.state != D2hJobState::aborted) job.copied_bytes += slots_[slot].chunk.bytes;
    release(slot);
    return true;
  }

  bool abort_job(uint64_t id) {
    const auto it = jobs_.find(id);
    if (it == jobs_.end() || it->second.state == D2hJobState::done || it->second.state == D2hJobState::aborted) {
      return false;
    }
    it->second.state = D2hJobState::aborted;
    queue_.erase(std::remove(queue_.begin(), queue_.end(), id), queue_.end());
    return true;
  }

  // Aborts every job not yet done; returns how many.  The ring then drains: poll_d2h and finish_cpu_copy until drained().
  size_t abort_all() {
    size_t n = 0;
    for (auto& [id, job] : jobs_) {
      if (job.state == D2hJobState::queued || job.state == D2hJobState::in_flight) {
        job.state = D2hJobState::aborted;
        ++n;
      }
    }
    queue_.clear();
    return n;
  }

  D2hJobState job_state(uint64_t id) const {
    const auto it = jobs_.find(id);
    return it == jobs_.end() ? D2hJobState::unknown : it->second.state;
  }
  // The slots a job's chunks still hold (an aborted job is settled once this is 0).
  size_t job_slots_held(uint64_t id) const {
    const auto it = jobs_.find(id);
    return it == jobs_.end() ? 0 : it->second.held_slots;
  }
  // The jobs done since the last call, in completion order (each job's pageable copy is then whole).
  std::vector<uint64_t> take_completed_jobs() { return std::exchange(completed_, {}); }
  // Forgets settled jobs (done, or aborted holding no slot).
  void forget_settled() {
    for (auto it = jobs_.begin(); it != jobs_.end();) {
      const bool settled = it->second.state == D2hJobState::done ||
                           (it->second.state == D2hJobState::aborted && it->second.held_slots == 0);
      it = settled ? jobs_.erase(it) : std::next(it);
    }
  }

  D2hSlotState slot_state(size_t slot) const { return slots_.at(slot).state; }
  size_t next_slot() const { return next_slot_; }
  size_t queued_jobs() const { return queue_.size(); }
  size_t inflight_slots() const { return inflight_.size(); }
  size_t cpu_pending_slots() const { return cpu_pending_.size(); }
  bool drained() const {
    if (!queue_.empty()) return false;
    for (const Slot& s : slots_) {
      if (s.state != D2hSlotState::free) return false;
    }
    return true;
  }
  // Something can move: a chunk can be issued, an event awaited, or a CPU copy done (true unless drained).
  bool can_progress() const {
    if (!inflight_.empty() || !cpu_pending_.empty()) return true;
    return !queue_.empty() && slots_[next_slot_].state == D2hSlotState::free;
  }

  // The slot states agree with the two FIFOs, in-flight chunks are in ring order behind next_slot, and each job's held
  // slots are the slots naming it.
  bool check_invariants() const {
    std::vector<int> seen(slots_.size(), 0);
    for (size_t s : inflight_) {
      if (s >= slots_.size() || slots_[s].state != D2hSlotState::d2h_inflight || seen[s]++) return false;
    }
    for (size_t s : cpu_pending_) {
      if (s >= slots_.size() || slots_[s].state != D2hSlotState::cpu_copy_pending || seen[s]++) return false;
    }
    std::unordered_map<uint64_t, size_t> held;
    for (size_t s = 0; s < slots_.size(); ++s) {
      if ((slots_[s].state != D2hSlotState::free) != (seen[s] == 1)) return false;
      if (slots_[s].state != D2hSlotState::free) ++held[slots_[s].chunk.job];
    }
    for (size_t i = 1; i < inflight_.size(); ++i) {
      if (slots_[inflight_[i]].chunk.seq <= slots_[inflight_[i - 1]].chunk.seq) return false;
    }
    for (const auto& [id, job] : jobs_) {
      const auto h = held.find(id);
      if (job.held_slots != (h == held.end() ? 0 : h->second)) return false;
      if (job.copied_bytes > job.issued_bytes || job.issued_bytes > job.bytes) return false;
    }
    return true;
  }

 private:
  struct Slot {
    D2hSlotState state = D2hSlotState::free;
    D2hRingChunk chunk;
  };
  struct Job {
    size_t bytes = 0;
    int64_t tag = -1;
    size_t chunks = 0;
    size_t issued_bytes = 0;
    size_t copied_bytes = 0;
    size_t held_slots = 0;
    D2hJobState state = D2hJobState::queued;
  };

  void release(size_t index) {
    Slot& slot = slots_[index];
    Job& job = jobs_.at(slot.chunk.job);
    --job.held_slots;
    if (job.state != D2hJobState::aborted && job.copied_bytes == job.bytes) {
      job.state = D2hJobState::done;
      completed_.push_back(slot.chunk.job);
    }
    slot.state = D2hSlotState::free;
    slot.chunk = D2hRingChunk{};
  }

  PageableD2hRingParams params_;
  std::vector<Slot> slots_;
  std::unordered_map<uint64_t, Job> jobs_;
  std::deque<uint64_t> queue_;        // jobs with chunks not yet issued, oldest first
  std::deque<size_t> inflight_;       // slots in d2h_inflight, issue order
  std::deque<size_t> cpu_pending_;    // slots in cpu_copy_pending, issue order
  std::vector<uint64_t> completed_;
  size_t next_slot_ = 0;
  uint64_t last_job_ = 0;
  uint64_t last_seq_ = 0;
};

}  // namespace flyx::cuda::paged
