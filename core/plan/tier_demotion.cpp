// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/tier_demotion.h"

#include <algorithm>
#include <functional>
#include <queue>
#include <tuple>
#include <utility>

namespace flyx::plan {
namespace {

using Candidate = TierDemotion::Candidate;

// The weights that may move, first to last: those that retire straight from the device, then by fewest pulls.  Within
// such a class, always the step with the fewest pageable bytes (the later one on ties), its last weight first, so the
// fullest step, which sizes the ring, grows as little as possible.
std::vector<int> demotion_order(const interfaces::ResourceManifest& manifest, const UseTimeline& uses,
                                const std::vector<Candidate>& weights) {
  using Class = std::pair<int, size_t>;  // host copy moves, pulls
  struct Movable {
    Class cls;
    int step;
    int id;
  };
  std::vector<Movable> movable;
  std::unordered_map<int, uint64_t> pageable_at;
  for (const Candidate& w : weights) {
    const UseTimeline::History h = uses[size_t(w.id)];
    if (w.pageable) {
      pageable_at[h.first_use()] += manifest.objects[size_t(w.id)].bytes;
    } else if (!w.keep_pinned) {
      movable.push_back({{w.device_only ? 0 : 1, h.pulls.size()}, h.first_use(), w.id});
    }
  }
  std::sort(movable.begin(), movable.end(), [](const Movable& a, const Movable& b) {
    if (a.cls != b.cls) return a.cls < b.cls;
    return std::tie(a.step, a.id) > std::tie(b.step, b.id);
  });

  std::vector<int> order;
  order.reserve(movable.size());
  using Next = std::tuple<uint64_t, int, size_t>;  // the step's pageable bytes, minus the step, its next weight
  for (size_t begin = 0; begin < movable.size();) {
    std::priority_queue<Next, std::vector<Next>, std::greater<>> steps;
    size_t end = begin;
    for (; end < movable.size() && movable[end].cls == movable[begin].cls; ++end) {
      const int step = movable[end].step;
      if (end == begin || step != movable[end - 1].step) steps.push({pageable_at[step], -step, end});
    }
    while (!steps.empty()) {
      const size_t at = std::get<2>(steps.top());
      steps.pop();
      const Movable& w = movable[at];
      order.push_back(w.id);
      const uint64_t filled = pageable_at[w.step] += manifest.objects[size_t(w.id)].bytes;
      if (at + 1 < end && movable[at + 1].step == w.step) steps.push({filled, -w.step, at + 1});
    }
    begin = end;
  }
  return order;
}

}  // namespace

TierDemotion::TierDemotion(const interfaces::ResourceManifest& manifest, const UseTimeline& uses,
                           const std::vector<Candidate>& weights, int ring_steps)
    : manifest_(manifest),
      uses_(uses),
      ring_steps_(uint64_t(ring_steps)),
      order_(demotion_order(manifest, uses, weights)) {
  for (const Candidate& w : weights) {
    const UseTimeline::History h = uses[size_t(w.id)];
    if (!w.pageable || h.pulls.empty()) continue;  // a weight no step pulls is never staged
    staged_peak_ = std::max(staged_peak_, staged_at_[h.first_use()] += manifest.objects[size_t(w.id)].bytes);
  }
}

std::vector<int> TierDemotion::take(uint64_t target, uint64_t* freed) {
  std::vector<int> taken;
  const uint64_t peak_before = staged_peak_;
  uint64_t net = 0;
  *freed = 0;
  while (next_ < order_.size() && (*freed == 0 || (net < target && *freed < target * 2))) {
    const int id = order_[next_++];
    const uint64_t bytes = manifest_.objects[size_t(id)].bytes;
    taken.push_back(id);
    *freed += bytes;
    const UseTimeline::History h = uses_[size_t(id)];
    if (!h.pulls.empty()) staged_peak_ = std::max(staged_peak_, staged_at_[h.first_use()] += bytes);
    const uint64_t ring = ring_steps_ * (staged_peak_ - peak_before);
    net = *freed > ring ? *freed - ring : 0;
  }
  return taken;
}

}  // namespace flyx::plan
