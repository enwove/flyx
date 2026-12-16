// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

// One manifest's time axis. Shared weights have multiple visits. Private state
// is indexed by object (including session identity), never by layer number.
class UseTimeline {
 public:
  static constexpr int kNever = std::numeric_limits<int>::max();
  struct History {
    std::vector<int> visits;
    std::vector<int> pulls;  // a weight is charged once per disjoint run
    bool written = false;

    int first_use() const { return visits.empty() ? -1 : visits.front(); }
  };

  explicit UseTimeline(const interfaces::ResourceManifest& m) : by_id_(m.objects.size()), count_(int(m.steps.size())) {
    for (int step = 0; step < count_; ++step) {
      for (const auto& u : m.steps[size_t(step)].uses) {
        if (u.object < 0 || u.object >= objects()) continue;  // walk validates references
        auto& h = by_id_[size_t(u.object)];
        h.written |= (uint8_t(u.access) & uint8_t(interfaces::Access::write)) != 0;
        if (!h.visits.empty() && h.visits.back() == step) continue;
        if (h.visits.empty() || h.visits.back() + 1 < step) h.pulls.push_back(step);
        h.visits.push_back(step);
      }
    }
  }

  int objects() const { return int(by_id_.size()); }
  const History& operator[](size_t id) const { return by_id_[id]; }
  std::span<const int> uses(int id) const {
    if (id < 0 || id >= objects()) return {};
    return by_id_[size_t(id)].visits;
  }
  int next_use(int id, int step) const {
    const auto visits = uses(id);
    const auto it = std::lower_bound(visits.begin(), visits.end(), step);
    return it == visits.end() ? kNever : *it;
  }
  int cyclic_distance(int id, int step) const {
    const auto visits = uses(id);
    if (visits.empty()) return kNever;
    const int next = next_use(id, step);
    return next == kNever ? (count_ - step) + visits.front() : next - step;
  }
  bool live(int id, int step, int ahead, bool held) const {
    const auto visits = uses(id);
    if (visits.empty()) return false;
    if (held) return visits.front() - ahead <= step && step <= visits.back();
    const int next = next_use(id, step);
    return next != kNever && next - step <= ahead;
  }

 private:
  std::vector<History> by_id_;
  int count_;
};

}  // namespace flyx::plan
