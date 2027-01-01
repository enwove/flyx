// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "backends/cuda/runtime/paged/arena_touches.h"

#include <algorithm>
#include <functional>
#include <unordered_set>
#include <utility>

namespace flyx::cuda::paged {

namespace {

// A piece of an object in the arena now.
struct LivePiece {
  int object;
  size_t offset, bytes, arena_offset;
  bool operator==(const LivePiece&) const = default;
};
struct LiveHash {
  size_t operator()(const LivePiece& p) const noexcept {
    size_t h = std::hash<int>{}(p.object);
    for (const size_t v : {p.arena_offset, p.bytes})
      h ^= std::hash<size_t>{}(v) + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
  }
};
LivePiece live_piece(const StepPiece& p) { return {p.object, p.offset, p.bytes, p.arena_offset}; }

class TouchReader {
 public:
  explicit TouchReader(const StepLists& lists) {
    for (const StepPiece& p : lists.pull_before_first) pull(p);
    for (size_t i = 0; i < lists.steps.size(); ++i) read(lists.steps[i], int(i));
    for (const LivePiece& p : live_) touch(p.arena_offset, p.bytes, int(lists.steps.size()) - 1);
  }
  ArenaTouches take() && { return std::move(out_); }

 private:
  void read(const StepEntry& step, int i) {
    if (step.has_workspace()) touch(step.workspace_arena_offset, step.workspace_bytes, i);
    for (const StepPiece& p : step.allocate)
      if (p.in_arena()) live_.insert(live_piece(p));
    for (const StepPiece& p : step.pull_for_next) pull(p);
    for (const StepPiece& p : step.write_back) write_back(p, i);
    for (const StepPiece& p : step.release) {
      if (!p.in_arena()) continue;
      touch(p.arena_offset, p.bytes, i);
      live_.erase(live_piece(p));
    }
  }

  void pull(const StepPiece& p) {
    if (!p.in_arena()) return;
    live_.insert(live_piece(p));
    if (p.promote_in_place && p.offset == 0) out_.promoted.push_back({p.arena_offset, p.arena_offset + p.bytes});
  }

  // A piece without a place in the arena is named by its bytes of the object: where those lie in the arena now.
  void write_back(const StepPiece& p, int step) {
    const auto wrote = [&](size_t at, size_t bytes) {
      touch(at, bytes, step);
      out_.write_backs.push_back(out_.touches.back());
    };
    if (p.in_arena()) return wrote(p.arena_offset, p.bytes);
    for (const LivePiece& l : live_) {
      if (l.object != p.object) continue;
      const size_t lo = std::max(p.offset, l.offset), hi = std::min(p.offset + p.bytes, l.offset + l.bytes);
      if (lo < hi) wrote(l.arena_offset + (lo - l.offset), hi - lo);
    }
  }

  void touch(size_t at, size_t bytes, int step) { out_.touches.push_back({at, at + bytes, step}); }

  std::unordered_set<LivePiece, LiveHash> live_;
  ArenaTouches out_;
};

}  // namespace

ArenaTouches arena_touches(const StepLists& lists) { return TouchReader(lists).take(); }

}  // namespace flyx::cuda::paged
