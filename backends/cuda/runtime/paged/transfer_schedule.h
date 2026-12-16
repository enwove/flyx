// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Cross-stream reuse of the pass arena. Compute and copy each run in FIFO order.
// A wait on one producer covers all earlier uses on that stream, even across ring wraps.
// The same rule orders a phase switch's in-place pool swaps (CopyLaneHazards): device-to-host evictions on one copy
// stream, host-to-device promotions and device-to-device relocations on the other.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace flyx::cuda::paged {

class RangeReaders {
 public:
  // Remember the latest reader per byte, splitting only at the new range's endpoints.
  void read(size_t lo, size_t bytes, int step) {
    if (!bytes) return;
    const size_t hi = end(lo, bytes);
    auto after = readers_.upper_bound(hi);
    const int prior = after == readers_.begin() ? -1 : std::prev(after)->second;
    auto first = readers_.lower_bound(lo);
    readers_.erase(first, after);
    readers_.emplace_hint(after, lo, step);
    readers_.emplace_hint(after, hi, prior);
  }

  int before_write(size_t lo, size_t bytes) const {
    if (!bytes) return -1;
    const size_t hi = end(lo, bytes);
    auto it = readers_.upper_bound(lo);
    int step = it == readers_.begin() ? -1 : std::prev(it)->second;
    for (; it != readers_.end() && it->first < hi; ++it) step = std::max(step, it->second);
    return step;
  }

 private:
  static size_t end(size_t lo, size_t bytes) {
    if (bytes > std::numeric_limits<size_t>::max() - lo) throw std::out_of_range("arena range overflow");
    return lo + bytes;
  }
  std::map<size_t, int> readers_;
};

struct StepFences {
  int pull_after_compute = -1;
  int compute_after_writeback = -1;
  bool record_compute = false;
};

template <class Step, class Visit>
void for_each_compute_write(const Step& step, bool use_workspace, Visit visit) {
  constexpr size_t outside = std::numeric_limits<size_t>::max();
  if (use_workspace && step.workspace_arena_offset != outside && step.workspace_bytes)
    visit(step.workspace_arena_offset, step.workspace_bytes);
  for (const auto& p : step.allocate)
    if (p.arena_offset != outside && p.bytes) visit(p.arena_offset, p.bytes);
}

// The walk already orders production before consumption. Compile the opposite
// edges here, after filtering out KV planes the session does not bind.
template <class Lists>
std::vector<StepFences> compile_arena_fences(const Lists& lists) {
  constexpr size_t outside = std::numeric_limits<size_t>::max();
  RangeReaders compute, copy;
  std::vector<StepFences> out(lists.steps.size());
  int compute_ordered = -1, copy_ordered = -1;
  for (size_t i = 0; i < lists.steps.size(); ++i) {
    const auto& step = lists.steps[i];
    auto& f = out[i];
    const bool workspace = lists.workspace_object >= 0 && step.workspace_arena_offset != outside;
    for_each_compute_write(step, workspace, [&](size_t off, size_t bytes) {
      f.compute_after_writeback = std::max(f.compute_after_writeback, copy.before_write(off, bytes));
    });
    for (const auto& p : step.pull_for_next) {
      if (p.arena_offset == outside) continue;
      f.pull_after_compute = std::max(f.pull_after_compute, compute.before_write(p.arena_offset, p.bytes));
    }
    if (f.compute_after_writeback <= copy_ordered) f.compute_after_writeback = -1;
    else copy_ordered = f.compute_after_writeback;
    if (f.pull_after_compute <= compute_ordered) f.pull_after_compute = -1;
    else {
      compute_ordered = f.pull_after_compute;
      out[size_t(compute_ordered)].record_compute = true;
    }

    // Pulls issued by i must be disjoint from its live data. Releases
    // protect *subsequent* pulls, including when a pass mixes VMM and arena pieces.
    if (workspace) compute.read(step.workspace_arena_offset, step.workspace_bytes, int(i));
    for (const auto& p : step.release) {
      if (p.arena_offset != outside) compute.read(p.arena_offset, p.bytes, int(i));
      else if (p.bytes) f.record_compute = true;
    }
    for (const auto& p : step.write_back) {
      if (!p.bytes) continue;
      if (p.arena_offset != outside) {
        copy.read(p.arena_offset, p.bytes, int(i));
      } else {
        // A dynamically bound write-back can lack a static offset. Until it
        // completes conservatively protect the whole arena against reuse.
        copy.read(0, outside, int(i));
      }
    }
    if (!step.write_back.empty()) {
      f.record_compute = true;
      compute_ordered = int(i);  // the write-back itself waits for compute i
    }
  }
  return out;
}

// ---- A phase switch's in-place pool swaps (PhaseSwitch::reserve_and_evict) ----
//
// Two FIFO copy lanes touch one device arena: d2h carries evictions (each reads the arena), h2d carries promotions,
// relocations and their bounce copies (each writes the arena, some read it too).  Copies are issued in batches; each
// closed batch gets a ticket (one event).  A batch waits only for the latest batch of the other lane that touched its
// bytes in a conflicting way (read after write, write after read or write); its own lane's order is the stream's.
// Host work a batch makes possible (freeing a promotion's pinned source, publishing an eviction's host copy) is
// deferred to the batch's completion: a pinned span is never handed out again, nor a host copy read, while a copy
// queued on the device can still touch it.
//
// Tickets carry the tracker's epoch: a completion from before reset() (a stale event) retires nothing.

enum class CopyLane : uint8_t { h2d = 0, d2h = 1 };

inline constexpr CopyLane other_lane(CopyLane lane) noexcept {
  return lane == CopyLane::h2d ? CopyLane::d2h : CopyLane::h2d;
}

struct ArenaAccess {
  size_t lo = 0;
  size_t bytes = 0;
  bool write = false;
};

struct LaneTicket {
  uint64_t epoch = 0;
  CopyLane lane = CopyLane::h2d;
  int seq = 0;  // 1, 2, ... per lane; 0 names no batch
};

template <class Deferred>
class CopyLaneHazards {
 public:
  // The batch of the other lane a batch on `lane` touching `accesses` must wait for before it is issued, 0 when no
  // pending batch conflicts or the lane already waits for a later one.  The caller must make the wait (an event
  // wait on the lane's stream): the result is remembered as waited for.
  int require(CopyLane lane, const std::vector<ArenaAccess>& accesses) {
    const LaneState& other = lanes_[idx(other_lane(lane))];
    int need = 0;
    for (const ArenaAccess& a : accesses) {
      if (!a.bytes) continue;
      // A write waits for every earlier access of its bytes, a read only for the writes.
      const int prior = a.write ? other.touched.before_write(a.lo, a.bytes) : other.written.before_write(a.lo, a.bytes);
      need = std::max(need, prior);
    }
    LaneState& self = lanes_[idx(lane)];
    if (need <= std::max(other.completed, self.waited_on_other)) return 0;
    self.waited_on_other = need;
    return need;
  }

  // Records a batch issued on `lane` (after its require()): its ticket, for its event and deferred work.
  LaneTicket close(CopyLane lane, const std::vector<ArenaAccess>& accesses) {
    LaneState& self = lanes_[idx(lane)];
    const int seq = ++self.issued;
    for (const ArenaAccess& a : accesses) {
      if (!a.bytes) continue;
      self.touched.read(a.lo, a.bytes, seq);
      if (a.write) self.written.read(a.lo, a.bytes, seq);
    }
    return {epoch_, lane, seq};
  }

  // Host work that may run only once batch `t` completed.  Refused (false) for a stale or already completed ticket.
  bool defer(LaneTicket t, Deferred work) {
    if (t.epoch != epoch_ || t.seq <= 0) return false;
    LaneState& self = lanes_[idx(t.lane)];
    if (t.seq > self.issued || t.seq <= self.completed) return false;
    self.deferred.push_back({t.seq, std::move(work)});
    return true;
  }

  // Batch `t` completed, and with it every earlier batch of its lane: the deferred work now due, in issue order.
  // A stale ticket (an earlier epoch) or one already covered returns nothing.
  std::vector<Deferred> complete(LaneTicket t) {
    std::vector<Deferred> due;
    if (t.epoch != epoch_) return due;
    LaneState& self = lanes_[idx(t.lane)];
    if (t.seq <= self.completed || t.seq > self.issued) return due;
    self.completed = t.seq;
    while (!self.deferred.empty() && self.deferred.front().first <= t.seq) {
      due.push_back(std::move(self.deferred.front().second));
      self.deferred.pop_front();
    }
    return due;
  }

  // The latest batch of `lane` with deferred work at or before `seq` (0: none), to complete before the host
  // depends on that work (the pinned room a promotion's source frees).
  int deferred_through(CopyLane lane, int seq) const {
    int last = 0;
    for (const auto& d : lanes_[idx(lane)].deferred) {
      if (d.first > seq) break;
      last = d.first;
    }
    return last;
  }

  LaneTicket ticket(CopyLane lane, int seq) const { return {epoch_, lane, seq}; }
  int issued(CopyLane lane) const { return lanes_[idx(lane)].issued; }
  int completed(CopyLane lane) const { return lanes_[idx(lane)].completed; }
  size_t deferred_count() const { return lanes_[0].deferred.size() + lanes_[1].deferred.size(); }
  uint64_t epoch() const { return epoch_; }

  // Forgets every batch and starts a new epoch.  Returns the deferred work of batches not known to have completed
  // (issue order per lane, h2d first), for the caller to undo or keep; none of it is due.
  std::vector<std::pair<LaneTicket, Deferred>> reset() {
    std::vector<std::pair<LaneTicket, Deferred>> undone;
    for (size_t l = 0; l < 2; ++l) {
      for (auto& d : lanes_[l].deferred) undone.push_back({{epoch_, CopyLane(l), d.first}, std::move(d.second)});
      lanes_[l] = LaneState{};
    }
    ++epoch_;
    return undone;
  }

 private:
  struct LaneState {
    RangeReaders touched;  // the latest batch reading or writing each byte
    RangeReaders written;  // the latest batch writing each byte
    int issued = 0;
    int completed = 0;
    int waited_on_other = 0;  // the latest batch of the other lane this lane's stream already waits for
    std::deque<std::pair<int, Deferred>> deferred;
  };
  static size_t idx(CopyLane lane) { return size_t(lane); }

  LaneState lanes_[2];
  uint64_t epoch_ = 1;
};

}  // namespace flyx::cuda::paged
