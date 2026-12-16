// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Cross-stream reuse of the pass arena. Compute and copy each run in FIFO order.
// A wait on one producer covers all earlier uses on that stream, even across ring wraps.
#pragma once

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <map>
#include <stdexcept>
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

}  // namespace flyx::cuda::paged
