// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// arena_touches (backends/cuda/runtime/paged/arena_touches.h) against a pass replayed byte by byte: random steps that
// allocate, pull, promote, write back (by place in the arena or by bytes of the object) and release pieces of a small
// arena beside a workspace, pieces still live at the end among them.  No GPU.
#include "backends/cuda/runtime/paged/arena_touches.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <vector>

#include "tests/common/check.h"

using flyx::test::check;
using namespace flyx::cuda::paged;

namespace {

constexpr size_t kArena = 96;
using Bytes = std::array<int, kArena>;  // a step for each byte of the arena, -1: none

// A pass as it is made: what lies where in the arena, and the last step that touched or wrote back each byte.
struct Replay {
  explicit Replay(unsigned seed) : rng(seed) { touched.fill(-1), written.fill(-1), promoted.fill(-1); }

  int pick(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
  bool is_free(size_t at, size_t bytes) const {
    return std::none_of(live.begin(), live.end(), [&](const StepPiece& p) {
      return p.arena_offset < at + bytes && at < p.arena_offset + p.bytes;
    });
  }
  static void mark(Bytes& to, size_t at, size_t bytes, int step) { std::fill_n(to.begin() + at, bytes, step); }

  // A piece at a free place, in `list`; none where the draw finds no room.
  void acquire(std::vector<StepPiece>& list, bool pulled) {
    StepPiece p;
    p.object = pick(0, 3);
    p.offset = size_t(pick(0, 3)) * 4;
    p.bytes = size_t(pick(0, 9));
    p.arena_offset = pick(0, 9) ? size_t(pick(0, int(kArena - 10))) : kNoArenaOffset;
    p.promote_in_place = pulled && !pick(0, 3);
    if (p.in_arena() && !is_free(p.arena_offset, p.bytes)) return;
    list.push_back(p);
    if (!p.in_arena()) return;
    live.push_back(p);
    if (p.promote_in_place && p.offset == 0) mark(promoted, p.arena_offset, p.bytes, 1);
  }

  void write_back(StepEntry& step, int i) {
    StepPiece p;
    if (!live.empty() && pick(0, 1)) {
      p = live[size_t(pick(0, int(live.size()) - 1))];
      mark(written, p.arena_offset, p.bytes, i);
    } else {  // named by the object's bytes alone
      p.object = pick(0, 3);
      p.offset = size_t(pick(0, 15));
      p.bytes = size_t(pick(0, 12));
      for (const StepPiece& l : live)
        for (size_t b = 0; b < l.bytes; ++b)
          if (l.object == p.object && l.offset + b >= p.offset && l.offset + b < p.offset + p.bytes)
            written[l.arena_offset + b] = i;
    }
    step.write_back.push_back(p);
  }

  StepLists pass(int steps) {
    StepLists lists;
    for (int n = pick(0, 3); n > 0; --n) acquire(lists.pull_before_first, true);
    for (int i = 0; i < steps; ++i) {
      StepEntry step;
      if (const size_t at = size_t(pick(0, 80)), bytes = size_t(pick(0, 12)); is_free(at, bytes)) {
        step.workspace_arena_offset = at;
        step.workspace_bytes = bytes;
        mark(touched, at, bytes, i);
      }
      for (int n = pick(0, 2); n > 0; --n) acquire(step.allocate, false);
      for (int n = pick(0, 2); n > 0; --n) acquire(step.pull_for_next, true);
      for (int n = pick(0, 2); n > 0; --n) write_back(step, i);
      for (const StepPiece& p : live) mark(touched, p.arena_offset, p.bytes, i);
      for (int n = pick(0, 3); n > 0 && !live.empty(); --n) {
        const size_t which = size_t(pick(0, int(live.size()) - 1));
        step.release.push_back(live[which]);
        live.erase(live.begin() + ptrdiff_t(which));
      }
      lists.steps.push_back(std::move(step));
    }
    return lists;
  }

  std::mt19937 rng;
  std::vector<StepPiece> live;
  Bytes touched, written, promoted;
};

Bytes last_steps(const std::vector<StepSpan>& spans) {
  Bytes out;
  out.fill(-1);
  for (const StepSpan& s : spans)
    for (size_t b = s.lo; b < s.hi; ++b) out[b] = std::max(out[b], s.step);
  return out;
}

}  // namespace

int main() {
  int wrong = 0, touched = 0, written = 0, promoted = 0;
  constexpr int kPasses = 20000;
  for (int seed = 0; seed < kPasses; ++seed) {
    Replay r{unsigned(seed)};
    const StepLists lists = r.pass(1 + seed % 12);
    const ArenaTouches got = arena_touches(lists);
    Bytes landed;
    landed.fill(-1);
    for (const SpanRange& p : got.promoted) Replay::mark(landed, p.lo, p.hi - p.lo, 1);
    if (last_steps(got.touches) != r.touched || last_steps(got.write_backs) != r.written || landed != r.promoted)
      ++wrong;
    touched += r.touched != Bytes{} && *std::max_element(r.touched.begin(), r.touched.end()) >= 0;
    written += *std::max_element(r.written.begin(), r.written.end()) >= 0;
    promoted += *std::max_element(r.promoted.begin(), r.promoted.end()) >= 0;
  }
  std::printf("arena_touches: %d passes, %d wrong (%d touch the arena, %d write back, %d promote)\n", kPasses, wrong,
              touched, written, promoted);
  check(wrong == 0, "every byte's last step is the replay's");
  check(touched > kPasses / 2 && written > kPasses / 2 && promoted > kPasses / 4, "the passes cover each case");
  return flyx::test::finish("arena_touches_test");
}
